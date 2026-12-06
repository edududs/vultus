"""Predicates behind the invariants several value objects share. Each type raises its own error."""

import math
from typing import cast

import numpy as np
from numpy.typing import NDArray


def is_unit_interval(value: float) -> bool:
    """A finite score, probability or confidence in `[0, 1]`."""
    return 0.0 <= value <= 1.0


def is_finite_non_negative(value: float) -> bool:
    """A duration or a timestamp in seconds since the source started."""
    return math.isfinite(value) and value >= 0.0


def as_array(value: object) -> NDArray[np.generic] | None:
    """`value` as a typed ndarray, or `None` when it is not one. Never copies."""
    return cast("NDArray[np.generic]", value) if isinstance(value, np.ndarray) else None


def finite_float32(value: object) -> NDArray[np.float32] | None:
    """`value` as a float32 ndarray whose every element is finite, or `None`. Never copies."""
    array = as_array(value)
    if array is None or array.dtype != np.float32 or not np.isfinite(array).all():
        return None
    return array.astype(np.float32, copy=False)


_COORDINATES = 2  # x, y in pixels


def point_count(value: object) -> int | None:
    """How many `(x, y)` rows a finite float32 `N x 2` array holds, or `None` when it is not one."""
    array = finite_float32(value)
    if array is None or array.ndim != _COORDINATES or array.shape[1] != _COORDINATES:
        return None
    return array.shape[0]
