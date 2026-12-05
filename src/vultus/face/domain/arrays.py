import numpy as np
from numpy.typing import NDArray

from vultus.shared.domain import as_array


def finite_float32(value: object) -> NDArray[np.float32] | None:
    """`value` as a float32 ndarray whose every element is finite, or `None`. Never copies."""
    array = as_array(value)
    if array is None or array.dtype != np.float32 or not np.isfinite(array).all():
        return None
    return array.astype(np.float32, copy=False)
