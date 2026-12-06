"""Shared kernel domain: value objects and errors every context may use."""

from .checks import as_array, finite_float32, is_finite_non_negative, is_unit_interval, point_count
from .errors import (
    CorruptModelError,
    InvalidBoundingBoxError,
    InvalidFrameError,
    InvalidValueError,
    MissingModelError,
    ModelDownloadError,
    UnknownModelError,
    VultusError,
)
from .expression import Expression, ExpressionReading
from .frame import Frame
from .geometry import BoundingBox
from .model_asset import ModelAsset, pull_hint
from .models import AssetStatus, ModelCatalogue
from .scene import FaceObservation, PersonObservation, SceneAnalysis

__all__ = [
    "AssetStatus",
    "BoundingBox",
    "CorruptModelError",
    "Expression",
    "ExpressionReading",
    "FaceObservation",
    "Frame",
    "InvalidBoundingBoxError",
    "InvalidFrameError",
    "InvalidValueError",
    "MissingModelError",
    "ModelAsset",
    "ModelCatalogue",
    "ModelDownloadError",
    "PersonObservation",
    "SceneAnalysis",
    "UnknownModelError",
    "VultusError",
    "as_array",
    "finite_float32",
    "is_finite_non_negative",
    "is_unit_interval",
    "point_count",
    "pull_hint",
]
