from enum import Enum
from typing import Self

from mediapipe import Image
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.components.containers.landmark import NormalizedLandmark

class RunningMode(Enum):
    IMAGE = "IMAGE"

class FaceLandmarkerOptions:
    running_mode: RunningMode
    num_faces: int
    def __init__(
        self,
        base_options: BaseOptions,
        running_mode: RunningMode = ...,
        num_faces: int = 1,
        min_face_detection_confidence: float = 0.5,
        min_face_presence_confidence: float = 0.5,
    ) -> None: ...

class FaceLandmarkerResult:
    face_landmarks: list[list[NormalizedLandmark]]

class FaceLandmarker:
    @classmethod
    def create_from_options(cls, options: FaceLandmarkerOptions) -> Self: ...
    def detect(self, image: Image) -> FaceLandmarkerResult: ...
    def close(self) -> None: ...
