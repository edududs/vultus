from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from vultus.learning.domain import (
    CardMetrics,
    EpochReport,
    ExpressionModelCard,
    FaceCropPolicy,
    ModelInterface,
    TrainingConfig,
    TrainingProvenance,
)

from .datasets import materialise
from .errors import EmptyDatasetError, ExportMismatchError
from .evaluation import evaluate
from .ports import ExpressionScorer, ExpressionTrainer, LabelledDataset, ModelStore

PARITY_SAMPLES = 256
DEFAULT_CROP = FaceCropPolicy()
"""v0.1.0's crop: FER+ faces come cropped, so a FER+-only run records it unchanged."""
PARITY_TOLERANCE = 1e-4
"""ONNX and PyTorch probabilities must agree within this, and on every top-1 (EXP-02)."""


@dataclass(frozen=True, slots=True)
class TrainingJob:
    """What to train: a model `name`, its data and the recipe. `test` is read only after export."""

    name: str
    dataset: str
    test_split: str
    train: LabelledDataset
    validation: LabelledDataset
    test: LabelledDataset
    config: TrainingConfig
    crop: FaceCropPolicy = DEFAULT_CROP
    """How the run's own faces were cropped, and so how the model must be fed (FTN-02)."""


def check_parity(
    expected: NDArray[np.float32], actual: NDArray[np.float32], tolerance: float = PARITY_TOLERANCE
) -> None:
    """Raise `ExportMismatchError` unless both models give the same top-1 and probabilities within
    `tolerance` on every sample."""
    if expected.shape != actual.shape:
        msg = f"exported model returned shape {actual.shape}, trained model {expected.shape}"
        raise ExportMismatchError(msg)
    delta = float(np.abs(expected - actual).max()) if expected.size else 0.0
    disagreements = int((expected.argmax(axis=1) != actual.argmax(axis=1)).sum()) if expected.size else 0
    if disagreements or delta > tolerance:
        msg = (
            f"exported model differs from the trained one: max |delta| = {delta:.2e} (tolerance "
            f"{tolerance:.0e}), top-1 differs on {disagreements} of {len(expected)} samples"
        )
        raise ExportMismatchError(msg)


def train_model(
    job: TrainingJob,
    *,
    trainer: ExpressionTrainer,
    scorer_for: Callable[[Path], ExpressionScorer],
    store: ModelStore,
    on_epoch: Callable[[EpochReport], None],
) -> ExpressionModelCard:
    """Fit, export, prove the export (EXP-02), then — and only then — evaluate on the test split and save
    the model card next to the model (EXP-03, EVL-05)."""
    train, validation = materialise(job.train), materialise(job.validation)
    if len(train) == 0 or len(validation) == 0:
        msg = "training and validation sets must both hold samples"
        raise EmptyDatasetError(msg)
    summary = trainer.fit(train, validation, job.config, on_epoch)
    path = store.model_path(job.name)
    trainer.export(path)
    scorer = scorer_for(path)
    sample = validation.images[:PARITY_SAMPLES]
    check_parity(trainer.predict(sample), scorer.score(sample))
    confusion = evaluate(scorer, materialise(job.test))
    card = ExpressionModelCard(
        name=job.name,
        model_file=path.name,
        model_sha256=store.digest(path),
        interface=ModelInterface(),
        crop=job.crop,
        training=TrainingProvenance(job.dataset, job.config, summary, trainer.versions),
        test=CardMetrics(job.test_split, confusion),
    )
    store.save_card(card)
    return card
