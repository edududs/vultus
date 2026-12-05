"""A prepared split on disk: one `.npz` with `images` (N, 48, 48) uint8 and `labels` (N,) int64."""

from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np

from vultus.learning.application.errors import DatasetError
from vultus.learning.domain import LabelledArrays, LabelledSample
from vultus.shared.domain import Expression, InvalidValueError

if TYPE_CHECKING:
    from numpy.typing import NDArray

_CLASSES = tuple(Expression)


class NpzLabelledDataset:
    """A prepared split held in memory (FER+ splits are ~57 MB in all)."""

    def __init__(self, path: Path) -> None:
        try:
            with np.load(path, allow_pickle=False) as data:
                images = cast("NDArray[np.uint8]", data["images"])
                labels = cast("NDArray[np.int64]", data["labels"])
            self._data = LabelledArrays(images, labels)
        except (OSError, KeyError, ValueError, InvalidValueError) as error:
            msg = f"{path} is not a prepared split: {error}"
            raise DatasetError(msg) from error

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, index: int) -> LabelledSample:
        if not 0 <= index < len(self._data):
            msg = f"index {index} outside [0, {len(self._data)})"
            raise IndexError(msg)
        return LabelledSample(self._data.images[index], _CLASSES[int(self._data.labels[index])])

    @property
    def classes(self) -> tuple[Expression, ...]:
        return _CLASSES


def save_split(path: Path, data: LabelledArrays) -> None:
    """Write `data` to `path` (`.npz`) atomically: a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.stem}.part.npz")
    np.savez(partial, images=data.images, labels=data.labels)
    partial.replace(path)
