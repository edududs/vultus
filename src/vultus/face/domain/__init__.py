"""Face domain: faces, landmarks and expression predictions."""

from .association import HEAD_ANCHOR, FaceAssignment, associate
from .face import Face, FaceLandmarks
from .geometry import DETECTION_MAX_SIDE, detection_size
from .prediction import ExpressionPrediction

__all__ = [
    "DETECTION_MAX_SIDE",
    "HEAD_ANCHOR",
    "ExpressionPrediction",
    "Face",
    "FaceAssignment",
    "FaceLandmarks",
    "associate",
    "detection_size",
]
