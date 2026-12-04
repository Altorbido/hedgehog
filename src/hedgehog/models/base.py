"""The interface every response-curve model implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np
from numpy.typing import ArrayLike

MIN_OBSERVATIONS = 5


class FitError(RuntimeError):
    """Raised when a curve can't be fitted to the data it was given."""


class ResponseCurve(ABC):
    """A fitted mapping from daily spend to daily response (revenue or conversions).

    Curves are fitted on *adstocked* spend (see :mod:`hedgehog.adstock`). Because
    Hedgehog uses normalised adstock, a constant daily spend ``s`` has an
    adstocked steady state of exactly ``s``, so a curve can be read directly as
    "if we spent ``s`` per day, we'd get ``predict(s)`` per day".

    To add a model, subclass this, give it a unique ``name`` and register it
    with :func:`hedgehog.models.register`.
    """

    name: ClassVar[str]
    n_params: ClassVar[int]

    @classmethod
    @abstractmethod
    def fit(cls, x: ArrayLike, y: ArrayLike) -> ResponseCurve:
        """Fit the curve to spend ``x`` and response ``y``. Raises :class:`FitError`."""

    @abstractmethod
    def predict(self, x: ArrayLike) -> np.ndarray:
        """Expected response at spend ``x``."""

    @abstractmethod
    def marginal(self, x: ArrayLike) -> np.ndarray:
        """Derivative of the response with respect to spend at ``x``."""

    @abstractmethod
    def params(self) -> dict[str, float]:
        """The fitted parameters, in original (unscaled) units."""


def prepare(x: ArrayLike, y: ArrayLike) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Validate inputs and scale both axes to roughly [0, 1].

    Fitting on scaled data keeps the optimiser well-conditioned whether a
    campaign spends $50 or $50,000 a day. Returns ``(x_scaled, y_scaled,
    x_scale, y_scale)``; models multiply their parameters back afterwards.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError(f"x and y must have the same shape, got {x.shape} and {y.shape}")
    mask = np.isfinite(x) & np.isfinite(y) & (x >= 0)
    x, y = x[mask], y[mask]
    if x.size < MIN_OBSERVATIONS:
        raise FitError(f"need at least {MIN_OBSERVATIONS} observations, got {x.size}")
    x_scale = float(x.max())
    y_scale = float(np.abs(y).max())
    if x_scale <= 0:
        raise FitError("no spend in the data")
    if y_scale <= 0:
        raise FitError("no response in the data")
    return x / x_scale, y / y_scale, x_scale, y_scale
