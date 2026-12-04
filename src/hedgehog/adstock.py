"""Adstock: the carry-over effect of past ad spend on today's results."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.signal import lfilter


def geometric_adstock(spend: ArrayLike, decay: float) -> np.ndarray:
    """Normalised geometric adstock.

    ``a[t] = (1 - decay) * spend[t] + decay * a[t-1]``

    ``decay`` is the share of yesterday's effect that carries into today (0 means
    no carry-over). Normalising by ``(1 - decay)`` means a constant spend ``s``
    has a steady state of exactly ``s``, so curves fitted on adstocked spend
    stay in "daily spend" units. The series starts at its steady state
    (``a[0] = spend[0]``) so the first days aren't biased low.
    """
    if not 0.0 <= decay < 1.0:
        raise ValueError(f"decay must be in [0, 1), got {decay}")
    x = np.asarray(spend, dtype=float)
    if x.size == 0 or decay == 0.0:
        return x.copy()
    out, _ = lfilter([1.0 - decay], [1.0, -decay], x, zi=[decay * x[0]])
    return out
