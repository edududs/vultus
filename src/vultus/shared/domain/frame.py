from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .checks import as_array, is_finite_non_negative
from .errors import InvalidFrameError

_NDIM = 3  # height, width, channels
_CHANNELS = 3  # BGR


@dataclass(frozen=True, slots=True, eq=False)
class Frame:
    """One image of a source: `index` from 0, `timestamp` in seconds since the source started.

    `image` is a `uint8` array of shape `H x W x 3`, BGR. The frame owns it from here on (AD-012):
    it is neither copied nor frozen, so callers must not mutate it afterwards.
    """

    index: int
    timestamp: float
    image: NDArray[np.uint8]

    def __post_init__(self) -> None:
        if self.index < 0:
            msg = f"frame index must be >= 0, got {self.index}"
            raise InvalidFrameError(msg)
        if not is_finite_non_negative(self.timestamp):
            msg = f"frame timestamp must be finite and >= 0, got {self.timestamp}"
            raise InvalidFrameError(msg)
        if not _is_bgr_image(self.image):
            msg = "frame image must be a uint8 array of shape H x W x 3 with H, W >= 1"
            raise InvalidFrameError(msg)

    @property
    def width(self) -> int:
        return self.image.shape[1]

    @property
    def height(self) -> int:
        return self.image.shape[0]


def _is_bgr_image(image: object) -> bool:
    array = as_array(image)
    if array is None or array.dtype != np.uint8 or array.ndim != _NDIM:
        return False
    height, width, channels = array.shape
    return channels == _CHANNELS and height >= 1 and width >= 1
