"""Logarithmic response curve: simple diminishing returns with no ceiling."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import OptimizeWarning, curve_fit

from hedgehog.models.base import FitError, ResponseCurve, prepare

_B_STARTS = (0.1, 0.5, 2.0)
_LOWER = (1e-6, 1e-4)
_UPPER = (1e4, 1e3)


def _log(x: np.ndarray, a: float, b: float) -> np.ndarray:
    return a * np.log1p(x / b)


@dataclass(frozen=True)
class LogCurve(ResponseCurve):
    """``a * ln(1 + x / b)``.

    Returns diminish from the first dollar but never fully flatten, which
    tends to be optimistic at high spend. It's a useful, easy-to-explain baseline
    to compare the Hill curve against.
    """

    a: float
    b: float

    name: ClassVar[str] = "log"
    n_params: ClassVar[int] = 2

    @classmethod
    def fit(cls, x: ArrayLike, y: ArrayLike) -> LogCurve:
        xn, yn, x_scale, y_scale = prepare(x, y)
        best: tuple[float, np.ndarray] | None = None
        for b0 in _B_STARTS:
            a0 = float(np.clip(yn.max() / np.log1p(1.0 / b0), 1e-3, 1e3))
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", OptimizeWarning)
                    params, _ = curve_fit(
                        _log, xn, yn, p0=(a0, b0), bounds=(_LOWER, _UPPER), maxfev=5000
                    )
            except (RuntimeError, ValueError):
                continue
            sse = float(np.sum((_log(xn, *params) - yn) ** 2))
            if best is None or sse < best[0]:
                best = (sse, params)
        if best is None:
            raise FitError("log curve did not converge")
        a, b = best[1]
        return cls(a=float(a * y_scale), b=float(b * x_scale))

    def predict(self, x: ArrayLike) -> np.ndarray:
        x = np.clip(np.asarray(x, dtype=float), 0.0, None)
        return _log(x, self.a, self.b)

    def marginal(self, x: ArrayLike) -> np.ndarray:
        x = np.clip(np.asarray(x, dtype=float), 0.0, None)
        return self.a / (self.b + x)

    def params(self) -> dict[str, float]:
        return {"a": self.a, "b": self.b}
