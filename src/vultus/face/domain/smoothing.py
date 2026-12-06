"""Steady expression readings: each track's scores follow a time-based moving average (SMO-01..07)."""

import math
from collections.abc import Collection, Mapping

import numpy as np
from numpy.typing import NDArray

from vultus.shared.domain import InvalidValueError

from .prediction import ExpressionPrediction

EXPRESSION_HALF_LIFE = 0.5
"""Seconds after which a new prediction carries half the weight: steady at 30 FPS, still follows a change
within about a second."""


class ExpressionSmoother:
    """An exponential moving average of each track's scores whose weight depends on elapsed time, not on how
    many frames arrived (NFR-02): `s <- s + a (p - s)` with `a = 1 - 2^(-dt / half_life)`.

    A track's state is dropped as soon as it is not among the people present; `half_life = 0` keeps no
    history (each reading is the latest prediction).
    """

    def __init__(self, half_life: float = EXPRESSION_HALF_LIFE) -> None:
        if not (math.isfinite(half_life) and half_life >= 0):
            msg = f"half_life must be finite and >= 0, got {half_life}"
            raise InvalidValueError(msg)
        self._half_life = half_life
        self._state: dict[int, tuple[float, NDArray[np.float64]]] = {}

    @property
    def half_life(self) -> float:
        return self._half_life

    @property
    def tracked(self) -> frozenset[int]:
        """The track ids that currently have state."""
        return frozenset(self._state)

    def update(
        self, timestamp: float, predictions: Mapping[int, ExpressionPrediction], present: Collection[int]
    ) -> dict[int, ExpressionPrediction]:
        """Fold this frame's predictions in and return the smoothed scores of the tracks that have one.

        `present` is every track id in the frame; state of any other id is dropped. A present track without a
        prediction keeps its state untouched.
        """
        if not math.isfinite(timestamp):
            msg = f"timestamp must be finite, got {timestamp}"
            raise InvalidValueError(msg)
        strangers = set(predictions) - set(present)
        if strangers:
            msg = f"predictions for tracks not present: {sorted(strangers)}"
            raise InvalidValueError(msg)
        self._state = {track_id: state for track_id, state in self._state.items() if track_id in present}
        smoothed: dict[int, ExpressionPrediction] = {}
        for track_id, prediction in predictions.items():
            scores = self._blend(self._state.get(track_id), timestamp, prediction.scores)
            self._state[track_id] = (timestamp, scores)
            smoothed[track_id] = ExpressionPrediction(scores.astype(np.float32))
        return smoothed

    def _blend(
        self, state: tuple[float, NDArray[np.float64]] | None, timestamp: float, scores: NDArray[np.float32]
    ) -> NDArray[np.float64]:
        latest = scores.astype(np.float64)
        if state is None or timestamp < state[0] or self._half_life == 0:
            return latest
        then, previous = state
        weight = 1.0 - 2.0 ** (-(timestamp - then) / self._half_life)
        return previous + weight * (latest - previous)
