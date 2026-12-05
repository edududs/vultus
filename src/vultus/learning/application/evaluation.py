import numpy as np
from numpy.typing import NDArray

from vultus.learning.domain import CLASS_COUNT, ConfusionMatrix, LabelledArrays
from vultus.shared.domain import InvalidValueError

from .errors import EmptyDatasetError
from .ports import ExpressionScorer

BATCH_SIZE = 512


def predict_classes(
    scorer: ExpressionScorer, images: NDArray[np.uint8], batch_size: int = BATCH_SIZE
) -> NDArray[np.int64]:
    """Top-1 class index per image (a tie goes to the earliest class), scored `batch_size` at a time."""
    tops: list[NDArray[np.int64]] = [np.empty(0, dtype=np.int64)]
    for start in range(0, len(images), batch_size):
        batch = images[start : start + batch_size]
        scores = scorer.score(batch)
        if scores.shape != (len(batch), CLASS_COUNT):
            msg = f"scorer returned shape {scores.shape}, expected ({len(batch)}, {CLASS_COUNT})"
            raise InvalidValueError(msg)
        tops.append(np.argmax(scores, axis=1).astype(np.int64))
    return np.concatenate(tops)


def evaluate(scorer: ExpressionScorer, data: LabelledArrays, batch_size: int = BATCH_SIZE) -> ConfusionMatrix:
    """Score every sample and tally predictions against labels (EVL-03, EVL-04)."""
    if len(data) == 0:
        msg = "cannot evaluate on an empty dataset"
        raise EmptyDatasetError(msg)
    return ConfusionMatrix.of(data.labels, predict_classes(scorer, data.images, batch_size))
