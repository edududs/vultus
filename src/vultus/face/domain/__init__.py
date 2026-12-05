"""Face domain: faces, landmarks and expression predictions."""

from .face import Face, FaceLandmarks
from .prediction import ExpressionPrediction

__all__ = ["ExpressionPrediction", "Face", "FaceLandmarks"]
