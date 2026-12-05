"""A labelled image folder: `<root>/<expression>/*.png|jpg|jpeg`, the "train your own" layout (R4)."""

from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from vultus.learning.application.errors import DatasetError
from vultus.learning.domain import MODEL_SIDE, LabelledSample
from vultus.shared.domain import Expression

IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg"})


class ImageFolderDataset:
    """Every image under an expression-named sub-folder, read as `side x side` grey (BT.601 luma, area
    resize — the model card's preprocessing). Files are listed once, sorted by relative path."""

    def __init__(self, root: Path, side: int = MODEL_SIDE) -> None:
        if not root.is_dir():
            msg = f"{root} is not a folder"
            raise DatasetError(msg)
        names = {expression.value for expression in Expression}
        foreign = sorted(child.name for child in root.iterdir() if child.is_dir() and child.name not in names)
        if foreign:
            msg = f"{root}: folders {foreign} are not expressions; use {[e.value for e in Expression]}"
            raise DatasetError(msg)
        files = [
            (path, expression)
            for expression in Expression
            if (root / expression.value).is_dir()
            for path in (root / expression.value).iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ]
        if not files:
            msg = f"{root} holds no .png/.jpg/.jpeg image under an expression folder (empty dataset)"
            raise DatasetError(msg)
        files.sort(key=lambda item: item[0].relative_to(root).as_posix())
        self._files = files
        self._side = side
        present = {expression for _, expression in files}
        self._classes = tuple(expression for expression in Expression if expression in present)

    def __len__(self) -> int:
        return len(self._files)

    def __getitem__(self, index: int) -> LabelledSample:
        if not 0 <= index < len(self._files):
            msg = f"index {index} outside [0, {len(self._files)})"
            raise IndexError(msg)
        path, expression = self._files[index]
        return LabelledSample(self._read(path), expression)

    @property
    def classes(self) -> tuple[Expression, ...]:
        return self._classes

    def _read(self, path: Path) -> NDArray[np.uint8]:
        # np.fromfile + imdecode instead of imread: imread cannot open non-ASCII paths on Windows
        encoded = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE) if encoded.size else None
        if image is None:
            msg = f"cannot decode {path}"
            raise DatasetError(msg)
        if image.shape != (self._side, self._side):
            image = cv2.resize(image, (self._side, self._side), interpolation=cv2.INTER_AREA)
        return np.asarray(image, dtype=np.uint8).reshape(self._side, self._side)
