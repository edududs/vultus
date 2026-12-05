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
