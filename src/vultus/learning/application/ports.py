from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from vultus.learning.domain import (
    EpochReport,
    ExpressionModelCard,
    KeptFace,
    LabelledArrays,
    LabelledSample,
    TakeMeta,
    TakeSummary,
    TrainingConfig,
    TrainingSummary,
)
from vultus.shared.domain import BoundingBox, Expression, Frame


class LabelledDataset(Protocol):
    """A finite, indexable set of labelled images."""

    def __len__(self) -> int:
        """How many samples the dataset holds."""
        ...

    def __getitem__(self, index: int) -> LabelledSample:
        """The sample at `index`, for `0 <= index < len(self)`; `IndexError` otherwise."""
        ...

    @property
    def classes(self) -> tuple[Expression, ...]:
        """The expressions this dataset's labels are drawn from, in `Expression` order (AD-012)."""
        ...


class ExpressionTrainer(Protocol):
    """Fits the expression network and hands out its best weights, as probabilities or as ONNX."""

    def fit(
        self,
        train: LabelledArrays,
        validation: LabelledArrays,
        config: TrainingConfig,
        on_epoch: Callable[[EpochReport], None],
    ) -> TrainingSummary:
        """Train on `train` for `config.epochs`, reporting each epoch; keep the weights of the epoch with the
        best accuracy on `validation` (TRN-04). Same seed and data on CPU -> same weights (TRN-02)."""
        ...

    def predict(self, images: NDArray[np.uint8]) -> NDArray[np.float32]:
        """Probabilities `(N, 7)` in `Expression` order for grey `(N, 48, 48)` images (kept weights)."""
        ...

    def export(self, path: Path) -> None:
        """Write the kept weights to `path` as ONNX per the model card's interface (EXP-01)."""
        ...

    @property
    def versions(self) -> tuple[tuple[str, str], ...]:
        """`(library, version)` pairs that produced the weights, for the model card."""
        ...


class ExpressionScorer(Protocol):
    """An exported expression model, ready to score faces."""

    def score(self, images: NDArray[np.uint8]) -> NDArray[np.float32]:
        """Probabilities `(N, 7)` in `Expression` order for grey `(N, 48, 48)` images."""
        ...


class ModelStore(Protocol):
    """Where trained models and their cards live."""

    def model_path(self, name: str) -> Path:
        """Where the ONNX file of model `name` goes; its folder exists."""
        ...

    def digest(self, path: Path) -> str:
        """SHA-256 of the file at `path`, lowercase hex."""
        ...

    def save_card(self, card: ExpressionModelCard) -> Path:
        """Write `card` as JSON next to its model; returns the card's path."""
        ...


class TakeWriter(Protocol):
    """Stores the faces of one take as they are kept. Nothing it writes is visible to readers of the take
    root until `finish`; `discard` leaves no trace (TAK-02, TAK-03)."""

    def add(self, frame: Frame, face: KeptFace) -> None:
        """Store `face`, cut out of `frame`, as the next face of its expression (TAK-01)."""
        ...

    def kept(self, expression: Expression) -> int:
        """How many faces of `expression` this take holds so far."""
        ...

    def finish(self, summary: TakeSummary) -> TakeMeta:
        """Record the take and make it visible as one complete take; returns what was recorded."""
        ...

    def discard(self) -> None:
        """Delete everything this take wrote. Idempotent; a no-op after `finish`."""
        ...


class FaceCropper(Protocol):
    """Turns a face in an image into the model's input pixels, the way the model card says (CRP-01..03)."""

    def crop(
        self, image: NDArray[np.uint8], box: BoundingBox, keypoints: NDArray[np.float32]
    ) -> NDArray[np.uint8]:
        """The `side x side` grey pixels of the face at `box` (5 keypoints, same pixels) in BGR `image`."""
        ...
