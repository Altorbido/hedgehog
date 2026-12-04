import numpy as np
import pandas as pd
import pytest

from hedgehog.fit import MIN_DAYS, daily_series, fit_dataset
from hedgehog.synthetic import DEMO_CAMPAIGNS


def test_every_demo_campaign_is_fitted(demo_report):
    assert not demo_report.skipped
    assert len(demo_report.fits) == len(DEMO_CAMPAIGNS)
    for f in demo_report.fits:
        assert {s.model for s in f.scores} == {"hill", "log"}
        assert f.scores[0].model == f.model  # best AIC first
        assert f.current_spend > 0


def test_fits_track_the_planted_truth(demo_df, demo_report):
    """Within the observed spend range, fitted revenue should be near the true curve."""
    truth = {c.campaign: c for c in DEMO_CAMPAIGNS}
    for f in demo_report.fits:
        c = truth[f.campaign]
        x = np.linspace(f.max_observed_spend * 0.3, f.max_observed_spend * 0.9, 20)
        expected = c.expected_conversions(x) * c.aov
        rel_err = np.abs(f.predict(x) - expected) / expected
        assert np.median(rel_err) < 0.25, f.key


def test_conversions_objective(demo_df):
    report = fit_dataset(demo_df, "conversions")
    assert all(f.objective == "conversions" for f in report.fits)


def test_revenue_objective_without_revenue_is_rejected(demo_df):
    with pytest.raises(ValueError, match="no revenue"):
        fit_dataset(demo_df.assign(revenue=0.0), "revenue")


def test_unknown_objective(demo_df):
    with pytest.raises(ValueError):
        fit_dataset(demo_df, "clicks")


def test_short_and_paused_campaigns_are_skipped_with_reasons(demo_df):
    short = demo_df[demo_df["campaign"] == "Search - Brand"].head(MIN_DAYS - 1)
    paused = demo_df[demo_df["campaign"] == "Retargeting - 7d"].copy()
    paused.loc[paused.index[-40:], "spend"] = 0
    df = pd.concat([short, paused])
    report = fit_dataset(df, "revenue")
    reasons = {s.campaign: s.reason for s in report.skipped}
    assert "days of data" in reasons["Search - Brand"]
    assert "paused" in reasons["Retargeting - 7d"]


def test_daily_series_fills_gaps_with_zero():
    df = pd.DataFrame({
        "date": pd.to_datetime(["2026-07-01", "2026-07-03"]),
        "spend": [10.0, 30.0], "conversions": [1.0, 3.0], "revenue": [5.0, 15.0],
    })
    s = daily_series(df)
    assert len(s) == 3
    assert s.loc["2026-07-02", "spend"] == 0


def test_flat_spend_is_flagged(demo_df):
    one = demo_df[demo_df["campaign"] == "Prospecting - Broad"].copy()
    one["spend"] = 1000.0 + np.random.default_rng(0).normal(0, 20, len(one))
    report = fit_dataset(one, "revenue")
    assert any("barely varied" in w for w in report.fits[0].warnings)
