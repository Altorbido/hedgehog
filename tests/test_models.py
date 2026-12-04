import numpy as np
import pytest

from hedgehog.adstock import geometric_adstock
from hedgehog.models import MODELS, FitError, HillCurve, LogCurve, register

X = np.linspace(50, 3000, 80)


@pytest.mark.parametrize(
    "truth",
    [HillCurve(beta=120, k=900, alpha=1.0), HillCurve(beta=80, k=1600, alpha=1.6),
     HillCurve(beta=30, k=200, alpha=0.8)],
)
def test_hill_recovers_planted_curve(truth):
    fitted = HillCurve.fit(X, truth.predict(X))
    # Parameters can trade off against each other; predictions inside the data can't.
    np.testing.assert_allclose(fitted.predict(X), truth.predict(X), rtol=0.02, atol=0.05)


def test_log_recovers_planted_curve():
    truth = LogCurve(a=500, b=400)
    fitted = LogCurve.fit(X, truth.predict(X))
    np.testing.assert_allclose(fitted.predict(X), truth.predict(X), rtol=0.01)


@pytest.mark.parametrize("curve", [HillCurve(120, 900, 1.3), LogCurve(500, 400)])
def test_marginal_matches_numeric_derivative(curve):
    h = 1e-3
    numeric = (curve.predict(X + h) - curve.predict(X - h)) / (2 * h)
    np.testing.assert_allclose(curve.marginal(X), numeric, rtol=1e-4)


def test_hill_is_scale_invariant():
    truth = HillCurve(beta=50_000, k=400_000, alpha=1.2)
    big_x = X * 1000
    fitted = HillCurve.fit(big_x, truth.predict(big_x))
    np.testing.assert_allclose(fitted.predict(big_x), truth.predict(big_x), rtol=0.02)


def test_fit_rejects_degenerate_input():
    with pytest.raises(FitError):
        HillCurve.fit([1, 2, 3], [1, 2, 3])
    with pytest.raises(FitError):
        LogCurve.fit(np.zeros(10), np.arange(10))
    with pytest.raises(ValueError):
        LogCurve.fit(np.arange(10), np.arange(9))


def test_register_rejects_name_clash():
    class Impostor(LogCurve):
        pass

    with pytest.raises(ValueError):
        register(Impostor)
    assert MODELS["log"] is LogCurve


def test_adstock_steady_state_equals_spend():
    out = geometric_adstock(np.full(50, 250.0), 0.6)
    np.testing.assert_allclose(out, 250.0)


def test_adstock_carries_over_a_pulse():
    x = np.zeros(10)
    x[0] = 0.0
    x[3] = 100.0
    out = geometric_adstock(x, 0.5)
    assert out[2] == 0
    assert out[3] == pytest.approx(50.0)
    assert out[4] == pytest.approx(25.0)
    assert out.sum() == pytest.approx(100.0, rel=0.01)  # nothing created or destroyed


def test_adstock_zero_decay_is_identity():
    x = np.array([5.0, 0.0, 7.0])
    np.testing.assert_array_equal(geometric_adstock(x, 0.0), x)


def test_adstock_rejects_bad_decay():
    with pytest.raises(ValueError):
        geometric_adstock([1.0], 1.0)
