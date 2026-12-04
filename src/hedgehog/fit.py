"""Fit a response curve to every campaign in a dataset.

For each campaign Hedgehog tries every registered model at every adstock decay
on a small grid, keeps the best decay per model, then picks the model with the
lowest AIC. Every model's score is kept so the UI can show how close the
alternatives were.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from hedgehog.adstock import geometric_adstock
from hedgehog.models import MODELS, FitError, ResponseCurve

Objective = Literal["revenue", "conversions"]
OBJECTIVES: tuple[Objective, ...] = ("revenue", "conversions")

DECAYS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
TRAILING_DAYS = 28  # window that defines a campaign's "current" daily spend
MIN_DAYS = 14
SHORT_HISTORY_DAYS = 28
LOW_VARIATION_CV = 0.15
WEAK_FIT_R2 = 0.3


@dataclass(frozen=True)
class ModelScore:
    model: str
    decay: float
    aic: float
    r2: float


@dataclass(frozen=True)
class CampaignFit:
    platform: str
    campaign: str
    objective: Objective
    curve: ResponseCurve
    decay: float
    r2: float
    n_days: int
    current_spend: float
    max_observed_spend: float
    scores: tuple[ModelScore, ...]
    warnings: tuple[str, ...] = ()

    @property
    def key(self) -> str:
        return f"{self.platform} | {self.campaign}"

    @property
    def model(self) -> str:
        return self.curve.name

    def predict(self, daily_spend: ArrayLike) -> np.ndarray:
        """Steady-state daily response if ``daily_spend`` were sustained."""
        return self.curve.predict(daily_spend)

    def marginal(self, daily_spend: ArrayLike) -> np.ndarray:
        """Extra response per extra unit of daily spend, at ``daily_spend``."""
        return self.curve.marginal(daily_spend)


@dataclass(frozen=True)
class SkippedCampaign:
    platform: str
    campaign: str
    reason: str

    @property
    def key(self) -> str:
        return f"{self.platform} | {self.campaign}"


@dataclass(frozen=True)
class FitReport:
    objective: Objective
    fits: tuple[CampaignFit, ...]
    skipped: tuple[SkippedCampaign, ...]


def daily_series(df: pd.DataFrame) -> pd.DataFrame:
    """Sum a campaign's rows per day and fill gaps with zeros.

    A missing day in an ad-platform export almost always means the campaign
    didn't deliver, so zero is the honest value, and the adstock needs an
    unbroken daily series.
    """
    s = df.groupby("date")[["spend", "conversions", "revenue"]].sum().sort_index()
    full = pd.date_range(s.index.min(), s.index.max(), freq="D")
    return s.reindex(full, fill_value=0.0)


def _aic(sse: float, n: int, k: int) -> float:
    return float(n * np.log(max(sse, 1e-12) / n) + 2 * k)


def fit_campaign(
    df: pd.DataFrame,
    objective: Objective,
    *,
    platform: str,
    campaign: str,
    models: Iterable[type[ResponseCurve]] | None = None,
) -> CampaignFit:
    """Fit one campaign's rows. Raises :class:`FitError` when there's too little signal."""
    series = daily_series(df)
    x = series["spend"].to_numpy(dtype=float)
    y = series[objective].to_numpy(dtype=float)
    n = len(x)
    if n < MIN_DAYS:
        raise FitError(f"only {n} days of data (need at least {MIN_DAYS})")
    if y.sum() <= 0:
        raise FitError(f"no {objective} recorded")
    current = float(x[-TRAILING_DAYS:].mean())
    if current <= 0:
        raise FitError(f"no spend in the last {TRAILING_DAYS} days (paused?)")

    ss_tot = float(np.sum((y - y.mean()) ** 2))
    best_per_model: dict[str, tuple[float, ResponseCurve, float, float]] = {}
    for model in models or MODELS.values():
        for decay in DECAYS:
            xa = geometric_adstock(x, decay)
            try:
                curve = model.fit(xa, y)
            except FitError:
                continue
            sse = float(np.sum((curve.predict(xa) - y) ** 2))
            aic = _aic(sse, n, model.n_params + 1)  # +1: the decay
            r2 = 1.0 - sse / ss_tot if ss_tot > 0 else 0.0
            prev = best_per_model.get(model.name)
            if prev is None or aic < prev[0]:
                best_per_model[model.name] = (aic, curve, decay, r2)

    if not best_per_model:
        raise FitError("no model could be fitted")

    scores = tuple(sorted(
        (ModelScore(name, d, aic, r2) for name, (aic, _, d, r2) in best_per_model.items()),
        key=lambda s: s.aic,
    ))
    _, curve, decay, r2 = best_per_model[scores[0].model]

    warnings: list[str] = []
    if n < SHORT_HISTORY_DAYS:
        warnings.append(f"Only {n} days of history, so treat this as a rough read.")
    cv = float(x.std() / x.mean()) if x.mean() > 0 else 0.0
    if cv < LOW_VARIATION_CV:
        warnings.append(
            "Spend barely varied, so the curve beyond today's budget is mostly a guess. "
            "A few days at different budgets would sharpen it."
        )
    if r2 < WEAK_FIT_R2:
        warnings.append(f"Weak fit (R² {r2:.2f}): spend explains little of the daily swings.")

    return CampaignFit(
        platform=platform,
        campaign=campaign,
        objective=objective,
        curve=curve,
        decay=decay,
        r2=r2,
        n_days=n,
        current_spend=current,
        max_observed_spend=float(x.max()),
        scores=scores,
        warnings=tuple(warnings),
    )


def fit_dataset(
    df: pd.DataFrame,
    objective: Objective,
    models: Iterable[type[ResponseCurve]] | None = None,
) -> FitReport:
    """Fit every (platform, campaign) in a normalised dataset."""
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}, got {objective!r}")
    if objective == "revenue" and df["revenue"].sum() <= 0:
        raise ValueError(
            "This data has no revenue (conversion value) column. Optimize for conversions instead."
        )
    model_list = list(models) if models is not None else None
    fits: list[CampaignFit] = []
    skipped: list[SkippedCampaign] = []
    for (platform, campaign), rows in df.groupby(["platform", "campaign"], sort=True):
        try:
            fits.append(
                fit_campaign(
                    rows, objective, platform=platform, campaign=campaign, models=model_list
                )
            )
        except FitError as exc:
            skipped.append(SkippedCampaign(platform, campaign, str(exc)))
    return FitReport(objective=objective, fits=tuple(fits), skipped=tuple(skipped))
