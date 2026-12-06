"""The Hungarian pairing of tracks and detections — the one door through which scipy enters the core
(AD-003 `LIBRARY_DOORS`)."""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from vultus.shared.domain import InvalidValueError

_MATRIX = 2


@dataclass(frozen=True, slots=True)
class Matching:
    """Which row (track) goes with which column (detection), and who is left over; every tuple sorted."""

    pairs: tuple[tuple[int, int], ...]
    unmatched_rows: tuple[int, ...]
    unmatched_columns: tuple[int, ...]


def match(iou: NDArray[np.float64], min_iou: float) -> Matching:
    """Pairs rows with columns by IoU (BYT-06): as many pairs with `IoU >= min_iou` as possible and, among
    those pairings, the least total `1 - IoU`. Pairs below `min_iou` are never returned.

    A gated pair costs `min(rows, columns) + 1`, more than any whole set of valid pairs, so the solver gives
    up any cost saving before it gives up a valid pair; gated pairs it still had to place are then dropped.
    """
    if not (math.isfinite(min_iou) and 0 < min_iou <= 1):
        msg = f"min_iou must be in (0, 1], got {min_iou}"
        raise InvalidValueError(msg)
    if iou.ndim != _MATRIX:
        msg = f"expected a rows x columns IoU matrix, got shape {iou.shape}"
        raise InvalidValueError(msg)
    # scipy.optimize takes ~0.6 s to import: only a tracking run pays it, `vlts --help` stays light (TRN-01)
    from scipy.optimize import linear_sum_assignment  # noqa: PLC0415

    rows, columns = iou.shape
    valid = iou >= min_iou
    cost = np.where(valid, 1.0 - iou, float(min(rows, columns) + 1))
    chosen_rows, chosen_columns = linear_sum_assignment(cost)
    pairs = tuple(
        (int(row), int(column))
        for row, column in zip(chosen_rows.tolist(), chosen_columns.tolist(), strict=True)
        if valid[row, column]
    )
    paired_rows = {row for row, _ in pairs}
    paired_columns = {column for _, column in pairs}
    return Matching(
        tuple(sorted(pairs)),
        tuple(row for row in range(rows) if row not in paired_rows),
        tuple(column for column in range(columns) if column not in paired_columns),
    )
