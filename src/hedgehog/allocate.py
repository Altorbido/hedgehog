"""Split a daily budget across campaigns to maximise total predicted response.

Two stages:

1. **Greedy.** Start every campaign at its minimum, then hand out the rest of
   the budget in small increments, each to the campaign whose next increment
   buys the most response. With concave curves that's already optimal.
2. **Polish.** S-shaped Hill curves (alpha > 1) fool the greedy pass: a
   campaign looks weak at its minimum even when it's strong at its current
   spend. So SLSQP refines both the greedy result and the current allocation,
   and the best of the three wins. The result is still a local optimum; see
   ROADMAP.md.

Guardrails reflect how media buyers actually work:

- ``min_share`` / ``max_share`` bound each campaign relative to its current
  spend (default 50%-200%), so no campaign is switched off or blown up overnight.
- ``extrapolation_cap`` stops recommendations from going far past the highest
  daily spend a campaign has actually run at. Beyond that the curve is a guess.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from hedgehog.fit import CampaignFit, Objective


@dataclass(frozen=True)
class Allocation:
    fit: CampaignFit
    current_spend: float
    recommended_spend: float
    min_spend: float
    max_spend: float

    @property
    def change(self) -> float:
        return self.recommended_spend - self.current_spend

    @property
    def change_pct(self) -> float:
        return self.change / self.current_spend if self.current_spend > 0 else 0.0

    @property
    def current_response(self) -> float:
        return float(self.fit.predict(self.current_spend))

    @property
    def recommended_response(self) -> float:
        return float(self.fit.predict(self.recommended_spend))

    @property
    def current_marginal(self) -> float:
        return float(self.fit.marginal(self.current_spend))

    @property
    def recommended_marginal(self) -> float:
        return float(self.fit.marginal(self.recommended_spend))

    @property
    def extrapolated(self) -> bool:
        """True when the recommendation is above any daily spend seen in the data."""
        return self.recommended_spend > self.fit.max_observed_spend * 1.0001


def efficiency(objective: Objective, response: float, spend: float) -> float:
    """ROAS for revenue, CPA for conversions. NaN when undefined."""
    if objective == "revenue":
        return response / spend if spend > 0 else float("nan")
    return spend / response if response > 0 else float("nan")


def marginal_efficiency(objective: Objective, marginal: float) -> float:
    """Marginal ROAS (revenue per extra $) or marginal CPA ($ per extra conversion)."""
    if objective == "revenue":
        return marginal
    return 1.0 / marginal if marginal > 0 else float("inf")


@dataclass(frozen=True)
class Plan:
    objective: Objective
    budget: float
    allocations: tuple[Allocation, ...]
    unallocated: float
    notes: tuple[str, ...] = ()

    @property
    def current_spend(self) -> float:
        return sum(a.current_spend for a in self.allocations)

    @property
    def recommended_spend(self) -> float:
        return sum(a.recommended_spend for a in self.allocations)

    @property
    def current_response(self) -> float:
        return sum(a.current_response for a in self.allocations)

    @property
    def recommended_response(self) -> float:
        return sum(a.recommended_response for a in self.allocations)

    @property
    def lift(self) -> float:
        return self.recommended_response - self.current_response

    @property
    def lift_pct(self) -> float:
        cur = self.current_response
        return self.lift / cur if cur > 0 else 0.0

    @property
    def current_efficiency(self) -> float:
        return efficiency(self.objective, self.current_response, self.current_spend)

    @property
    def recommended_efficiency(self) -> float:
        return efficiency(self.objective, self.recommended_response, self.recommended_spend)

    def to_records(self) -> list[dict[str, object]]:
        """One flat dict per campaign: what the API, CSV export and CLI emit."""
        rows = []
        for a in self.allocations:
            rows.append(
                {
                    "platform": a.fit.platform,
                    "campaign": a.fit.campaign,
                    "model": a.fit.model,
                    "r2": round(a.fit.r2, 4),
                    "adstock_decay": a.fit.decay,
                    "current_spend": round(a.current_spend, 2),
                    "recommended_spend": round(a.recommended_spend, 2),
                    "change_pct": round(a.change_pct, 4),
                    f"current_{self.objective}": round(a.current_response, 2),
                    f"recommended_{self.objective}": round(a.recommended_response, 2),
                    "current_marginal": round(
                        marginal_efficiency(self.objective, a.current_marginal), 4
                    ),
                    "recommended_marginal": round(
                        marginal_efficiency(self.objective, a.recommended_marginal), 4
                    ),
                    "extrapolated": a.extrapolated,
                    "warnings": " ".join(a.fit.warnings),
                }
            )
        return rows


def _total(fits: Sequence[CampaignFit], x: np.ndarray) -> float:
    return float(sum(float(f.predict(xi)) for f, xi in zip(fits, x, strict=True)))


def _greedy(
    fits: Sequence[CampaignFit], lo: np.ndarray, hi: np.ndarray, to_place: float, steps: int
) -> np.ndarray:
    alloc = lo.copy()
    if to_place <= 0:
        return alloc
    step = to_place / steps
    placed = 0.0
    tolerance = 1e-9 * max(to_place, 1.0)
    while to_place - placed > tolerance:
        room = hi - alloc
        open_ = room > tolerance
        if not open_.any():
            break
        inc = np.minimum(min(step, to_place - placed), room)
        gains = np.full(len(fits), -np.inf)
        for i in np.flatnonzero(open_):
            gain = float(fits[i].predict(alloc[i] + inc[i]) - fits[i].predict(alloc[i]))
            gains[i] = gain / inc[i]
        best = int(np.argmax(gains))
        alloc[best] += inc[best]
        placed += inc[best]
    return alloc


def _polish(
    fits: Sequence[CampaignFit], start: np.ndarray, lo: np.ndarray, hi: np.ndarray, total: float
) -> np.ndarray | None:
    """SLSQP refinement, in units scaled so the problem is well-conditioned."""
    if total <= 0 or len(fits) < 2:
        return None
    x_scale = total
    y_scale = max(_total(fits, start), 1e-9)

    def neg(z: np.ndarray) -> float:
        return -_total(fits, z * x_scale) / y_scale

    def neg_grad(z: np.ndarray) -> np.ndarray:
        m = np.array([float(f.marginal(xi)) for f, xi in zip(fits, z * x_scale, strict=True)])
        return -m * x_scale / y_scale

    res = minimize(
        neg,
        start / x_scale,
        jac=neg_grad,
        method="SLSQP",
        bounds=list(zip(lo / x_scale, hi / x_scale, strict=True)),
        constraints=[{"type": "eq", "fun": lambda z: z.sum() - 1.0,
                      "jac": lambda z: np.ones_like(z)}],
        options={"maxiter": 300, "ftol": 1e-12},
    )
    x = np.clip(res.x * x_scale, lo, hi)
    if abs(x.sum() - total) > 1e-6 * total:
        return None
    return x


def allocate(
    fits: Iterable[CampaignFit],
    budget: float | None = None,
    *,
    min_share: float = 0.5,
    max_share: float = 2.0,
    extrapolation_cap: float | None = 1.25,
    steps: int = 2000,
) -> Plan:
    """Allocate ``budget`` per day (default: the campaigns' current total) across ``fits``."""
    fits = list(fits)
    if not fits:
        raise ValueError("Nothing to allocate: no campaign could be fitted.")
    if not 0 <= min_share <= 1 <= max_share:
        raise ValueError("need 0 <= min_share <= 1 <= max_share")
    objective = fits[0].objective
    if any(f.objective != objective for f in fits):
        raise ValueError("all fits must share one objective")

    current = np.array([f.current_spend for f in fits])
    budget = float(current.sum()) if budget is None else float(budget)
    if budget < 0:
        raise ValueError("budget can't be negative")

    lo = current * min_share
    hi = current * max_share
    if extrapolation_cap is not None:
        observed = np.array([f.max_observed_spend for f in fits])
        hi = np.minimum(hi, observed * extrapolation_cap)
    hi = np.maximum(hi, lo)

    notes: list[str] = []
    if lo.sum() > budget:
        lo = lo * (budget / lo.sum())
        notes.append(
            "The budget is below the combined campaign minimums, so the minimums were scaled down "
            "proportionally."
        )

    to_place = budget - lo.sum()
    capacity = float((hi - lo).sum())
    if to_place > capacity + 1e-9:
        notes.append(
            f"{to_place - capacity:,.0f}/day couldn't be placed without pushing campaigns past "
            "their limits. Raise the max share or add campaigns."
        )
        to_place = capacity

    alloc = _greedy(fits, lo, hi, to_place, steps)
    total = float(alloc.sum())
    candidates = [alloc]
    for start in (alloc, np.clip(current, lo, hi)):
        polished = _polish(fits, start, lo, hi, total)
        if polished is not None:
            candidates.append(polished)
    alloc = max(candidates, key=lambda x: _total(fits, x))

    allocations = tuple(
        Allocation(fit=f, current_spend=float(c), recommended_spend=float(a),
                   min_spend=float(mn), max_spend=float(mx))
        for f, c, a, mn, mx in zip(fits, current, alloc, lo, hi, strict=True)
    )
    return Plan(
        objective=objective,
        budget=budget,
        allocations=allocations,
        unallocated=max(budget - float(alloc.sum()), 0.0),
        notes=tuple(notes),
    )
