"""What the OpenCV-backed sources share."""

from typing import cast

import numpy as np
from numpy.typing import NDArray

from vultus.capture.domain import SourceUnavailableError
from vultus.shared.domain import as_array


def bgr_image(image: object, origin: str) -> NDArray[np.uint8]:
    """OpenCV's decoded `MatLike` as the `uint8` array a `Frame` takes; `Frame` checks the shape."""
    array = as_array(image)
    if array is None or array.dtype != np.uint8:
        msg = f"{origin} did not decode to an 8-bit image"
        raise SourceUnavailableError(msg)
    return cast("NDArray[np.uint8]", array)
