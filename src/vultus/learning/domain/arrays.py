from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray

from vultus.shared.domain import Expression, InvalidValueError, as_array

MODEL_SIDE = 48
"""The expression model sees `MODEL_SIDE x MODEL_SIDE` grey faces."""
CLASS_COUNT = len(Expression)
_STACK_NDIM = 3


def _is_image_stack(value: object) -> bool:
    array = as_array(value)
    return (
        array is not None
        and array.dtype == np.uint8
        and array.ndim == _STACK_NDIM
        and array.shape[1:] == (MODEL_SIDE, MODEL_SIDE)
    )


def _are_labels(value: object, count: int) -> bool:
    array = as_array(value)
    if array is None or array.dtype != np.int64 or array.shape != (count,):
        return False
    labels = cast("NDArray[np.int64]", array)
    return count == 0 or bool(labels.min() >= 0 and labels.max() < CLASS_COUNT)


@dataclass(frozen=True, slots=True, eq=False)
class LabelledArrays:
    """A whole dataset in model shape. Owns its arrays (AD-012).

    `images` uint8 `(N, 48, 48)` grey; `labels` int64 `(N,)`, each the index of its `Expression` in
    `tuple(Expression)` order. `N` may be 0.
    """

    images: NDArray[np.uint8]
    labels: NDArray[np.int64]

    def __post_init__(self) -> None:
        if not _is_image_stack(self.images):
            msg = f"images must be a uint8 array of shape (N, {MODEL_SIDE}, {MODEL_SIDE})"
            raise InvalidValueError(msg)
        if not _are_labels(self.labels, self.images.shape[0]):
            msg = f"labels must be {self.images.shape[0]} int64 class indices in [0, {CLASS_COUNT})"
            raise InvalidValueError(msg)

    def __len__(self) -> int:
        return int(self.images.shape[0])

    def counts(self) -> NDArray[np.int64]:
        """Samples per class, `(7,)` in `Expression` order."""
        return np.bincount(self.labels, minlength=CLASS_COUNT).astype(np.int64)
