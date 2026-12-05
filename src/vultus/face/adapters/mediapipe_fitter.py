"""The MediaPipe Face Landmarker behind `LandmarkFitter`. Import it only through `mediapipe_landmarker`."""

from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from numpy.typing import NDArray


class MediaPipeFitter:
    """One face per image, CPU (the Windows wheel has no GPU delegate), still-image mode."""

    def __init__(self, model_path: Path) -> None:
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def fit(self, rgb: NDArray[np.uint8], /) -> NDArray[np.float32] | None:
        result = self._landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not result.face_landmarks:
            return None
        return np.array([(point.x, point.y) for point in result.face_landmarks[0]], dtype=np.float32)

    def close(self) -> None:
        self._landmarker.close()
