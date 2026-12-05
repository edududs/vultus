"""Shared kernel domain: value objects and errors every context may use."""

from .checks import as_array, is_finite_non_negative, is_unit_interval
from .errors import (
    InvalidBoundingBoxError,
    InvalidFrameError,
    InvalidValueError,
    ModelDownloadError,
    VultusError,
)
from .expression import Expression, ExpressionReading
from .frame import Frame
from .geometry import BoundingBox
from .model_asset import ModelAsset
from .scene import FaceObservation, PersonObservation, SceneAnalysis

__all__ = [
    "BoundingBox",
    "Expression",
    "ExpressionReading",
    "FaceObservation",
    "Frame",
    "InvalidBoundingBoxError",
    "InvalidFrameError",
    "InvalidValueError",
    "ModelAsset",
    "ModelDownloadError",
    "PersonObservation",
    "SceneAnalysis",
    "VultusError",
    "as_array",
    "is_finite_non_negative",
    "is_unit_interval",
]
