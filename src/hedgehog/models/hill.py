"""Hill saturation curve: the standard marketing-mix response shape."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import OptimizeWarning, curve_fit

from hedgehog.models.base import FitError, ResponseCurve, prepare

# (k, alpha) starting points, in scaled units. Hill fits have local minima,
# so a few starts are cheap insurance.
_STARTS = ((0.5, 1.0), (1.0, 1.0), (2.0, 1.5))
_LOWER = (1e-6, 1e-3, 0.3)
_UPPER = (100.0, 50.0, 5.0)


def _hill(x: np.ndarray, beta: float, k: float, alpha: float) -> np.ndarray:
    xa = np.power(x, alpha)
    return beta * xa / (xa + np.power(k, alpha))


@dataclass(frozen=True)
class HillCurve(ResponseCurve):
    """``beta * x^alpha / (x^alpha + k^alpha)``.

    - ``beta``: the ceiling, the most this campaign can deliver per day.
    - ``k``: daily spend at which half the ceiling is reached.
    - ``alpha``: shape. Above 1 the curve is S-shaped (slow start, then
      acceleration, then saturation); at or below 1 returns diminish from the
      first dollar.
    """

    beta: float
    k: float
    alpha: float

    name: ClassVar[str] = "hill"
    n_params: ClassVar[int] = 3

    @classmethod
    def fit(cls, x: ArrayLike, y: ArrayLike) -> HillCurve:
        xn, yn, x_scale, y_scale = prepare(x, y)
        best: tuple[float, np.ndarray] | None = None
        for k0, a0 in _STARTS:
            at_mean = _hill(np.array(xn.mean()), 1.0, k0, a0)
            beta0 = float(np.clip(yn.mean() / max(float(at_mean), 1e-6), 0.01, 50.0))
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", OptimizeWarning)
                    params, _ = curve_fit(
                        _hill, xn, yn, p0=(beta0, k0, a0),
                        bounds=(_LOWER, _UPPER), maxfev=5000,
                    )
            except (RuntimeError, ValueError):
                continue
            sse = float(np.sum((_hill(xn, *params) - yn) ** 2))
            if best is None or sse < best[0]:
                best = (sse, params)
        if best is None:
            raise FitError("Hill curve did not converge")
        beta, k, alpha = best[1]
        return cls(beta=float(beta * y_scale), k=float(k * x_scale), alpha=float(alpha))

    def predict(self, x: ArrayLike) -> np.ndarray:
        x = np.clip(np.asarray(x, dtype=float), 0.0, None)
        return _hill(x, self.beta, self.k, self.alpha)

    def marginal(self, x: ArrayLike) -> np.ndarray:
        x = np.clip(np.asarray(x, dtype=float), 1e-9, None)
        ka = self.k**self.alpha
        xa = np.power(x, self.alpha)
        return self.beta * self.alpha * ka * np.power(x, self.alpha - 1) / (xa + ka) ** 2

    def params(self) -> dict[str, float]:
        return {"beta": self.beta, "k": self.k, "alpha": self.alpha}
