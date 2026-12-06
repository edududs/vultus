"""ByteTrack's constant-velocity Kalman filter (KAL-01..06), vectorised over `n` tracks and advanced by
elapsed seconds instead of frames.

State `cx, cy, a, h, vcx, vcy, va, vh` (centre, aspect ratio `w / h`, height and their velocities);
measurement `cx, cy, a, h`. Velocities are per `REFERENCE_PERIOD` (one frame at 30 FPS), so ByteTrack's noise
model holds verbatim: predicting by one reference period is exactly ByteTrack's one-frame step, and a gap of
dropped frames (NFR-02) moves the box and widens its uncertainty in proportion to the time that passed.
"""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from vultus.shared.domain import InvalidValueError

REFERENCE_PERIOD = 1 / 30
"""Seconds per ByteTrack step: its constants were tuned on 30 FPS video (track buffer 30 frames = 1 s)."""
STD_WEIGHT_POSITION = 1 / 20
STD_WEIGHT_VELOCITY = 1 / 160
_STATE, _MEASURED = 8, 4
_ASPECT_STD, _ASPECT_VELOCITY_STD, _ASPECT_MEASUREMENT_STD = 1e-2, 1e-5, 1e-1


@dataclass(frozen=True, slots=True)
class MotionState:
    """Gaussian beliefs of `n` tracks: `mean (n, 8)` and `covariance (n, 8, 8)`, float64, owned (AD-012)."""

    mean: NDArray[np.float64]
    covariance: NDArray[np.float64]

    def __post_init__(self) -> None:
        n = self.mean.shape[0] if self.mean.ndim == 2 else -1  # noqa: PLR2004 - a matrix
        if self.mean.shape != (n, _STATE) or self.covariance.shape != (n, _STATE, _STATE):
            shapes = f"{self.mean.shape}, {self.covariance.shape}"
            msg = f"expected means (n, 8) and covariances (n, 8, 8), got {shapes}"
            raise InvalidValueError(msg)


def _diagonal(variances: NDArray[np.float64]) -> NDArray[np.float64]:
    """`(n, k)` variances → `(n, k, k)` diagonal matrices."""
    n, k = variances.shape
    matrices = np.zeros((n, k, k))
    matrices[:, np.arange(k), np.arange(k)] = variances
    return matrices


def _height_scaled(
    heights: NDArray[np.float64], weights: list[float], aspect_std: float
) -> NDArray[np.float64]:
    """Per-track standard deviations `[w·h, w·h, aspect_std, w·h]` for each of `weights`, side by side."""
    columns: list[NDArray[np.float64]] = []
    for weight in weights:
        scaled = weight * heights
        columns.extend([scaled, scaled, np.full_like(heights, aspect_std), scaled])
    return np.stack(columns, axis=1)


def initiate(measurements: NDArray[np.float64]) -> MotionState:
    """New tracks at `measurements (n, 4)`, standing still, with ByteTrack's initial spread (KAL-06)."""
    heights = measurements[:, 3]
    position = _height_scaled(heights, [2 * STD_WEIGHT_POSITION], _ASPECT_STD)
    velocity = _height_scaled(heights, [10 * STD_WEIGHT_VELOCITY], _ASPECT_VELOCITY_STD)
    mean = np.hstack([measurements, np.zeros_like(measurements)]).astype(np.float64)
    return MotionState(mean, _diagonal(np.square(np.hstack([position, velocity]))))


def predict(state: MotionState, elapsed: float) -> MotionState:
    """The beliefs `elapsed` seconds later (KAL-01, KAL-05): `elapsed / REFERENCE_PERIOD` ByteTrack steps."""
    if not (math.isfinite(elapsed) and elapsed >= 0):
        msg = f"elapsed must be a finite number of seconds >= 0, got {elapsed}"
        raise InvalidValueError(msg)
    steps = elapsed / REFERENCE_PERIOD
    motion = np.eye(_STATE)
    motion[:_MEASURED, _MEASURED:] = steps * np.eye(_MEASURED)
    heights = state.mean[:, 3]
    position = _height_scaled(heights, [STD_WEIGHT_POSITION], _ASPECT_STD)
    velocity = _height_scaled(heights, [STD_WEIGHT_VELOCITY], _ASPECT_VELOCITY_STD)
    noise = _diagonal(steps * np.square(np.hstack([position, velocity])))
    return MotionState(state.mean @ motion.T, motion @ state.covariance @ motion.T + noise)


def update(state: MotionState, measurements: NDArray[np.float64]) -> MotionState:
    """The beliefs after each track sees its row of `measurements (n, 4)` (KAL-02..04)."""
    if measurements.shape != (state.mean.shape[0], _MEASURED):
        msg = f"expected one measurement (n, 4) per state, got {measurements.shape} for {state.mean.shape[0]}"
        raise InvalidValueError(msg)
    noise = _diagonal(
        np.square(_height_scaled(state.mean[:, 3], [STD_WEIGHT_POSITION], _ASPECT_MEASUREMENT_STD))
    )
    projected = state.covariance[:, :_MEASURED, :_MEASURED] + noise
    cross = state.covariance[:, :, :_MEASURED]
    gain = np.linalg.solve(projected, cross.transpose(0, 2, 1)).transpose(0, 2, 1)
    innovation = measurements - state.mean[:, :_MEASURED]
    mean = state.mean + np.einsum("nij,nj->ni", gain, innovation)
    covariance = state.covariance - gain @ projected @ gain.transpose(0, 2, 1)
    return MotionState(mean, (covariance + covariance.transpose(0, 2, 1)) / 2)
