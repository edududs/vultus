"""Shared kernel domain: value objects and errors every context may use."""

from .errors import InvalidBoundingBoxError, InvalidFrameError, InvalidValueError, VultusError
from .geometry import BoundingBox

__all__ = [
    "BoundingBox",
    "InvalidBoundingBoxError",
    "InvalidFrameError",
    "InvalidValueError",
    "VultusError",
]
