import bisect
from collections.abc import Sequence

import numpy as np

from vultus.learning.domain import MODEL_SIDE, LabelledArrays, LabelledSample
from vultus.shared.domain import Expression, InvalidValueError

from .ports import LabelledDataset

_INDEX = {expression: index for index, expression in enumerate(Expression)}


def materialise(dataset: LabelledDataset) -> LabelledArrays:
    """Read every sample into model-shaped arrays. Each sample must already be `48 x 48` grey."""
    count = len(dataset)
    images = np.empty((count, MODEL_SIDE, MODEL_SIDE), dtype=np.uint8)
    labels = np.empty(count, dtype=np.int64)
    for index in range(count):
        sample = dataset[index]
        if sample.image.shape != (MODEL_SIDE, MODEL_SIDE):
            msg = f"sample {index} has shape {sample.image.shape}, expected {MODEL_SIDE}x{MODEL_SIDE} grey"
            raise InvalidValueError(msg)
        images[index] = sample.image
        labels[index] = _INDEX[sample.label]
    return LabelledArrays(images, labels)


class Subset:
    """The samples of `dataset` at `indices`, in that order."""

    def __init__(self, dataset: LabelledDataset, indices: Sequence[int]) -> None:
        size = len(dataset)
        outside = [index for index in indices if not 0 <= index < size]
        if outside:
            msg = f"indices {outside[:5]} outside [0, {size})"
            raise InvalidValueError(msg)
        self._dataset = dataset
        self._indices = list(indices)

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, index: int) -> LabelledSample:
        if not 0 <= index < len(self._indices):
            msg = f"index {index} outside [0, {len(self._indices)})"
            raise IndexError(msg)
        return self._dataset[self._indices[index]]

    @property
    def classes(self) -> tuple[Expression, ...]:
        return self._dataset.classes


def _union(parts: Sequence[LabelledDataset]) -> tuple[Expression, ...]:
    present = {expression for part in parts for expression in part.classes}
    return tuple(expression for expression in Expression if expression in present)


class Concatenated:
    """`parts` one after the other, in order (FTN-01: FER+ then the owner's faces)."""

    def __init__(self, parts: Sequence[LabelledDataset]) -> None:
        self._parts = list(parts)
        self._starts = [0]
        for part in self._parts:
            self._starts.append(self._starts[-1] + len(part))

    def __len__(self) -> int:
        return self._starts[-1]

    def __getitem__(self, index: int) -> LabelledSample:
        if not 0 <= index < len(self):
            msg = f"index {index} outside [0, {len(self)})"
            raise IndexError(msg)
        part = bisect.bisect_right(self._starts, index) - 1
        return self._parts[part][index - self._starts[part]]

    @property
    def classes(self) -> tuple[Expression, ...]:
        return _union(self._parts)


class Repeated:
    """`dataset` `times` times over, in order (each pass the same samples)."""

    def __init__(self, dataset: LabelledDataset, times: int) -> None:
        if times < 1:
            msg = f"times must be >= 1, got {times}"
            raise InvalidValueError(msg)
        self._dataset = dataset
        self._times = times

    def __len__(self) -> int:
        return len(self._dataset) * self._times

    def __getitem__(self, index: int) -> LabelledSample:
        if not 0 <= index < len(self):
            msg = f"index {index} outside [0, {len(self)})"
            raise IndexError(msg)
        return self._dataset[index % len(self._dataset)]

    @property
    def classes(self) -> tuple[Expression, ...]:
        return self._dataset.classes
