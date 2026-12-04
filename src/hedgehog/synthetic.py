"""Realistic fake ad data with known ground-truth curves.

Used for the dashboard's demo, and in tests to check that fitting recovers
curves we planted. Spend follows a bounded random walk with a weekly rhythm
and daily noise, which is the kind of budget variation that makes curves
identifiable. Conversions are Poisson draws, and revenue is conversions times
a noisy average order value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from hedgehog.adstock import geometric_adstock


@dataclass(frozen=True)
class SyntheticCampaign:
    platform: str
    campaign: str
    base_spend: float  # typical daily spend
    beta: float        # Hill ceiling, conversions/day
    k: float           # half-saturation spend
    alpha: float       # Hill shape
    decay: float       # adstock carry-over
    aov: float         # average order value

    def expected_conversions(self, daily_spend: np.ndarray | float) -> np.ndarray:
        x = np.power(np.asarray(daily_spend, dtype=float), self.alpha)
        return self.beta * x / (x + self.k**self.alpha)


# A plausible DTC brand's account. Brand search and retargeting are saturated,
# TikTok has headroom, and prospecting sits in the middle.
DEMO_CAMPAIGNS: tuple[SyntheticCampaign, ...] = (
    SyntheticCampaign("Meta", "Prospecting - Broad", 1200, 90, 1500, 1.1, 0.30, 68),
    SyntheticCampaign("Meta", "Retargeting - 7d", 400, 30, 250, 1.0, 0.20, 74),
    SyntheticCampaign("Google", "Search - Brand", 300, 45, 120, 1.0, 0.00, 70),
    SyntheticCampaign("Google", "Search - Generic", 900, 70, 1400, 1.0, 0.10, 65),
    SyntheticCampaign("Google", "Performance Max", 1000, 110, 1800, 1.2, 0.25, 66),
    SyntheticCampaign("TikTok", "Spark Ads - UGC", 350, 80, 1600, 1.3, 0.40, 58),
)


def generate(
    campaigns: tuple[SyntheticCampaign, ...] = DEMO_CAMPAIGNS,
    *,
    n_days: int = 120,
    start: str = "2026-07-01",
    seed: int = 7,
) -> pd.DataFrame:
    """Return a normalised dataset (same columns as :mod:`hedgehog.ingest`)."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=n_days, freq="D")
    weekday = 1 + 0.10 * np.sin(2 * np.pi * np.arange(n_days) / 7)
    frames = []
    for c in campaigns:
        walk = np.exp(np.cumsum(rng.normal(0.0, 0.07, n_days)))
        level = np.clip(c.base_spend * walk, 0.35 * c.base_spend, 2.5 * c.base_spend)
        spend = level * weekday * rng.lognormal(0.0, 0.15, n_days)
        expected = c.expected_conversions(geometric_adstock(spend, c.decay))
        conversions = rng.poisson(expected).astype(float)
        revenue = conversions * c.aov * rng.lognormal(0.0, 0.08, n_days)
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "platform": c.platform,
                    "campaign": c.campaign,
                    "spend": spend.round(2),
                    "conversions": conversions,
                    "revenue": revenue.round(2),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)
