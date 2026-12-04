import numpy as np
import pytest

from hedgehog.allocate import allocate, efficiency, marginal_efficiency
from hedgehog.fit import CampaignFit, ModelScore
from hedgehog.models import HillCurve, LogCurve


def make_fit(name, curve, current, max_observed=None, objective="revenue"):
    return CampaignFit(
        platform="Test", campaign=name, objective=objective, curve=curve, decay=0.0, r2=0.9,
        n_days=90, current_spend=current, max_observed_spend=max_observed or current * 3,
        scores=(ModelScore(curve.name, 0.0, 0.0, 0.9),),
    )


@pytest.fixture
def concave_fits():
    return [
        make_fit("strong", LogCurve(a=3000, b=500), 500),
        make_fit("weak", LogCurve(a=800, b=500), 500),
        make_fit("middling", LogCurve(a=1500, b=500), 500),
    ]


def test_budget_is_conserved_and_bounds_respected(concave_fits):
    plan = allocate(concave_fits, 1500)
    assert plan.recommended_spend == pytest.approx(1500)
    for a in plan.allocations:
        assert a.min_spend - 1e-6 <= a.recommended_spend <= a.max_spend + 1e-6


def test_money_moves_toward_higher_marginal_return(concave_fits):
    plan = allocate(concave_fits)
    by_name = {a.fit.campaign: a for a in plan.allocations}
    assert by_name["strong"].change > 0
    assert by_name["weak"].change < 0
    assert plan.lift > 0


def test_campaigns_off_their_limits_end_at_equal_marginal_return(concave_fits):
    plan = allocate(concave_fits, 1500, min_share=0.0, max_share=10, extrapolation_cap=None)
    interior = [a for a in plan.allocations
                if a.min_spend + 1 < a.recommended_spend < a.max_spend - 1]
    assert len(interior) >= 2
    margins = [a.recommended_marginal for a in interior]
    assert max(margins) - min(margins) < 0.02 * np.mean(margins)
    # The weak campaign is a corner solution: its first dollar earns less than the
    # others' last, so it's switched off.
    weak = next(a for a in plan.allocations if a.fit.campaign == "weak")
    assert weak.recommended_spend == pytest.approx(0, abs=1)


@pytest.mark.parametrize("alpha", [1.0, 2.0, 3.5])
@pytest.mark.parametrize("beta", [150, 600, 2000])
def test_matches_brute_force_optimum_with_s_curves(alpha, beta):
    fits = [
        make_fit("s-curve", HillCurve(beta=beta, k=600, alpha=alpha), 600, max_observed=1200),
        make_fit("steady", LogCurve(a=400, b=300), 600),
    ]
    plan = allocate(fits)
    a0, a1 = plan.allocations
    grid = np.linspace(a0.min_spend, a0.max_spend, 4001)
    other = plan.budget - grid
    ok = (other >= a1.min_spend - 1e-9) & (other <= a1.max_spend + 1e-9)
    totals = fits[0].predict(grid[ok]) + fits[1].predict(other[ok])
    assert plan.recommended_response >= totals.max() - 1e-3 * abs(totals.max())


def test_extrapolation_cap_limits_growth():
    fits = [make_fit("a", LogCurve(5000, 100), 500, max_observed=600),
            make_fit("b", LogCurve(10, 100), 500)]
    plan = allocate(fits, extrapolation_cap=1.25)
    a = next(x for x in plan.allocations if x.fit.campaign == "a")
    assert a.recommended_spend == pytest.approx(750)
    assert a.extrapolated


def test_unplaceable_budget_is_reported(concave_fits):
    plan = allocate(concave_fits, 100_000)
    assert plan.unallocated > 0
    assert plan.notes


def test_tiny_budget_scales_minimums(concave_fits):
    plan = allocate(concave_fits, 300)
    assert plan.recommended_spend == pytest.approx(300)
    assert any("below" in n for n in plan.notes)


def test_rejects_mixed_objectives_and_empty_input():
    with pytest.raises(ValueError):
        allocate([])
    with pytest.raises(ValueError):
        allocate([make_fit("a", LogCurve(1, 1), 10),
                  make_fit("b", LogCurve(1, 1), 10, objective="conversions")])


def test_efficiency_helpers():
    assert efficiency("revenue", 300, 100) == 3
    assert efficiency("conversions", 4, 100) == 25
    assert marginal_efficiency("conversions", 0.04) == pytest.approx(25)
    assert marginal_efficiency("conversions", 0) == float("inf")


def test_demo_plan_improves_on_current(demo_report):
    plan = allocate(demo_report.fits)
    assert plan.lift_pct > 0.01
    assert plan.recommended_spend == pytest.approx(plan.budget, rel=1e-6)
    records = plan.to_records()
    assert len(records) == len(demo_report.fits)
    assert {"current_revenue", "recommended_revenue", "extrapolated"} <= set(records[0])
