"""Response-curve models. Each one maps daily spend to daily response."""

from hedgehog.models.base import FitError, ResponseCurve
from hedgehog.models.hill import HillCurve
from hedgehog.models.log import LogCurve

MODELS: dict[str, type[ResponseCurve]] = {}


def register(model: type[ResponseCurve]) -> type[ResponseCurve]:
    """Make a model available to :func:`hedgehog.fit.fit_dataset`. Usable as a decorator."""
    if model.name in MODELS and MODELS[model.name] is not model:
        raise ValueError(f"a model named {model.name!r} is already registered")
    MODELS[model.name] = model
    return model


register(HillCurve)
register(LogCurve)

__all__ = ["MODELS", "FitError", "HillCurve", "LogCurve", "ResponseCurve", "register"]
