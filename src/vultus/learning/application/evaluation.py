import numpy as np
from numpy.typing import NDArray

from vultus.learning.domain import CLASS_COUNT, ConfusionMatrix, LabelledArrays
from vultus.shared.domain import InvalidValueError

from .errors import EmptyDatasetError
from .ports import ExpressionScorer

BATCH_SIZE = 512


def score_all(
    scorer: ExpressionScorer, images: NDArray[np.uint8], batch_size: int = BATCH_SIZE
) -> NDArray[np.float32]:
    """Probabilities `(N, 7)` for every image, scored `batch_size` at a time."""
    rows: list[NDArray[np.float32]] = [np.empty((0, CLASS_COUNT), dtype=np.float32)]
    for start in range(0, len(images), batch_size):
        batch = images[start : start + batch_size]
        scores = scorer.score(batch)
        if scores.shape != (len(batch), CLASS_COUNT):
            msg = f"scorer returned shape {scores.shape}, expected ({len(batch)}, {CLASS_COUNT})"
            raise InvalidValueError(msg)
        rows.append(scores.astype(np.float32, copy=False))
    return np.concatenate(rows)


def predict_classes(
    scorer: ExpressionScorer, images: NDArray[np.uint8], batch_size: int = BATCH_SIZE
) -> NDArray[np.int64]:
    """Top-1 class index per image (a tie goes to the earliest class), scored `batch_size` at a time."""
    return np.argmax(score_all(scorer, images, batch_size), axis=1).astype(np.int64)


def evaluate(scorer: ExpressionScorer, data: LabelledArrays, batch_size: int = BATCH_SIZE) -> ConfusionMatrix:
    """Score every sample and tally predictions against labels (EVL-03, EVL-04)."""
    if len(data) == 0:
        msg = "cannot evaluate on an empty dataset"
        raise EmptyDatasetError(msg)
    return ConfusionMatrix.of(data.labels, predict_classes(scorer, data.images, batch_size))
