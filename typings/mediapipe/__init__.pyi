# Minimal stubs for the parts of mediapipe 1.3 that Vultus uses (the package ships no types).

from enum import Enum

import numpy as np
from numpy.typing import NDArray

class ImageFormat(Enum):
    SRGB = 1

class Image:
    def __init__(self, image_format: ImageFormat, data: NDArray[np.uint8]) -> None: ...
