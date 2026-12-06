"""Comparing crops and models on the owner's takes (STU-01/02, CMP-01..03): the crop grid, the choice of a
cell, scores per condition group and the FER+ guardrail."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from vultus.shared.domain import InvalidValueError

from .metrics import ConfusionMatrix
from .model_card import FaceCropPolicy

STUDY_SCALES = (1.0, 1.1, 1.25, 1.4, 1.5)
FACE_SIZES = (("< 64 px", 0.0, 64.0), ("64-127 px", 64.0, 128.0), (">= 128 px", 128.0, math.inf))
"""Face-box longer side buckets, `[low, high)` pixels in the frame."""
GUARDRAIL_PP = 2.0
"""How far below the first row's FER+ accuracy, in percentage points, a model may fall unflagged."""


def study_grid(base: FaceCropPolicy) -> tuple[FaceCropPolicy, ...]:
    """The 10 cells (5 scales x unaligned/eye-line), `base` first (added if off the grid) so ties keep it."""
    cells = [
        FaceCropPolicy(scale, base.border, aligned) for scale in STUDY_SCALES for aligned in (False, True)
    ]
    first = [cell for cell in cells if (cell.scale, cell.aligned) == (base.scale, base.aligned)]
    return (*(first or [base]), *(cell for cell in cells if cell not in first))


def best_cell(scores: Sequence[float]) -> int:
    """The index of the highest score; the earliest on a tie (STU-02)."""
    if not scores:
        msg = "no cell to choose from"
        raise InvalidValueError(msg)
    return max(range(len(scores)), key=lambda i: (scores[i], -i))


def breaches_guardrail(first_accuracy: float, accuracy: float) -> bool:
    """CMP-03: more than `GUARDRAIL_PP` below the first row (exactly at the limit is within it)."""
    return round((first_accuracy - accuracy) * 100, 9) > GUARDRAIL_PP


@dataclass(frozen=True, slots=True)
class GroupScore:
    """One condition group's confusion, `None` when no face of the evaluated set falls in it."""

    name: str
    matrix: ConfusionMatrix | None


def condition_groups(
    tags: Sequence[tuple[str, ...]], face_px: Sequence[float]
) -> list[tuple[str, NDArray[np.bool_]]]:
    """Masks over faces: each tag with and without it (tags sorted), then each face-size bucket."""
    if len(tags) != len(face_px):
        msg = f"{len(tags)} tag sets for {len(face_px)} face sizes"
        raise InvalidValueError(msg)
    groups: list[tuple[str, NDArray[np.bool_]]] = []
    for tag in sorted({tag for face in tags for tag in face}):
        carried = np.array([tag in face for face in tags], dtype=np.bool_)
        groups += [(tag, carried), (f"no {tag}", ~carried)]
    sizes = np.asarray(face_px, dtype=np.float64)
    groups += [(name, (sizes >= low) & (sizes < high)) for name, low, high in FACE_SIZES]
    return groups


def grouped_scores(
    labels: NDArray[np.int64],
    predictions: NDArray[np.int64],
    groups: Sequence[tuple[str, NDArray[np.bool_]]],
) -> list[GroupScore]:
    if labels.shape != predictions.shape:
        msg = f"{labels.shape[0]} labels for {predictions.shape[0]} predictions"
        raise InvalidValueError(msg)
    return [
        GroupScore(name, ConfusionMatrix.of(labels[mask], predictions[mask]) if mask.any() else None)
        for name, mask in groups
    ]
