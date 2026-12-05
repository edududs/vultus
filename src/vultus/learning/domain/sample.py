from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from vultus.shared.domain import Expression, InvalidValueError, as_array

_GREY_NDIM = 2
_COLOUR_NDIM = 3
_CHANNELS = 3


def _is_image(value: object) -> bool:
    array = as_array(value)
    if array is None or array.dtype != np.uint8:
        return False
    if array.ndim == _COLOUR_NDIM and array.shape[2] != _CHANNELS:
        return False
    return array.ndim in {_GREY_NDIM, _COLOUR_NDIM} and array.shape[0] >= 1 and array.shape[1] >= 1


@dataclass(frozen=True, slots=True, eq=False)
class LabelledSample:
    """A training image and its expression. Owns `image` (AD-012): uint8, `H x W` or `H x W x 3`."""

    image: NDArray[np.uint8]
    label: Expression

    def __post_init__(self) -> None:
        if not _is_image(self.image):
            msg = "image must be a uint8 array of shape H x W or H x W x 3 with H, W >= 1"
            raise InvalidValueError(msg)
