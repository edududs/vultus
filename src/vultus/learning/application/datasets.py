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
