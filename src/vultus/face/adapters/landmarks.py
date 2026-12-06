"""Face landmarks: MediaPipe Face Landmarker (Apache-2.0) fitted on a crop around each face (LMK-01..06).

MediaPipe takes ~1.3 s to import and pulls in matplotlib: it is imported only when a landmarker is built
(MDL-04).
"""

from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from vultus.face.domain import (
    LANDMARK_CROP_SCALE,
    Face,
    FaceLandmarks,
    centroid_inside,
    landmark_crop,
    to_frame,
)
from vultus.shared.domain import Frame, ModelAsset

FACE_LANDMARKER = ModelAsset(
    name="face-landmarker",
    url="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    sha256="64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    filename="face_landmarker.task",
    license="Apache-2.0",
)


class LandmarkFitter(Protocol):
    """Fits one face's landmarks to an RGB image."""

    def fit(self, rgb: NDArray[np.uint8], /) -> NDArray[np.float32] | None:
        """The points normalised to the image (`N x 2`, `0..1` across it), or `None` when no face fits."""
        ...

    def close(self) -> None: ...


class CroppingFaceLandmarker:
    """Fits landmarks on the square around each face and maps them back to frame pixels."""

    def __init__(self, fitter: LandmarkFitter, *, crop_scale: float = LANDMARK_CROP_SCALE) -> None:
        self._fitter = fitter
        self._crop_scale = crop_scale
        self._closed = False

    def landmarks(self, frame: Frame, face: Face) -> FaceLandmarks | None:
        region = landmark_crop(face.box, frame.width, frame.height, scale=self._crop_scale)
        if region is None:
            return None
        crop = frame.image[region.y1 : region.y2, region.x1 : region.x2]
        rgb = np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), dtype=np.uint8)
        normalised = self._fitter.fit(rgb)
        if normalised is None:
            return None
        points = to_frame(normalised, region)
        return FaceLandmarks(points) if centroid_inside(points, face.box) else None

    def close(self) -> None:
        if not self._closed:
            self._fitter.close()
            self._closed = True


def mediapipe_landmarker(model_path: Path) -> CroppingFaceLandmarker:
    """The landmarker on the `.task` file at `model_path` (resolved and verified by the caller, MDL-03)."""
    from vultus.face.adapters.mediapipe_fitter import MediaPipeFitter  # noqa: PLC0415 - MediaPipe on demand

    return CroppingFaceLandmarker(MediaPipeFitter(model_path))
