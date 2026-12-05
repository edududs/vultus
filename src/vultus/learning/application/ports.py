from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from vultus.learning.domain import (
    EpochReport,
    ExpressionModelCard,
    LabelledArrays,
    LabelledSample,
    TrainingConfig,
    TrainingSummary,
)
from vultus.shared.domain import Expression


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
