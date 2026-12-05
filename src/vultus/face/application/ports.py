from collections.abc import Sequence
from typing import Protocol

from vultus.face.domain import ExpressionPrediction, Face, FaceLandmarks
from vultus.shared.domain import Frame


class FaceDetector(Protocol):
    """Finds the faces in a frame."""

    def detect(self, frame: Frame) -> Sequence[Face]:
        """Every face in `frame`; empty when there is none."""
        ...


class FaceLandmarker(Protocol):
    """Fits landmarks to a face."""

    def landmarks(self, frame: Frame, face: Face) -> FaceLandmarks | None:
        """The landmarks of `face` in `frame`, in pixel coordinates; `None` when no fit is found."""
        ...


class ExpressionClassifier(Protocol):
    """Reads the expression each face shows."""

    def classify(self, frame: Frame, faces: Sequence[Face]) -> Sequence[ExpressionPrediction]:
        """One prediction per face, same length and order as `faces`; empty in, empty out.

        Cropping and alignment from `frame` are the adapter's job.
        """
        ...
