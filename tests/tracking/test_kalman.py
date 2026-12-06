"""KAL-01..06: ByteTrack's constant-velocity Kalman filter over `cx, cy, a, h`, advanced by seconds."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.typing import NDArray

from vultus.shared.domain import InvalidValueError
from vultus.tracking.domain.kalman import REFERENCE_PERIOD, MotionState, initiate, predict, update

WP, WV = 1 / 20, 1 / 160  # ByteTrack's std weights, written out again so a changed constant is caught
BOX = np.array([300.0, 200.0, 0.5, 160.0])

centre = st.floats(min_value=0.0, max_value=2000.0)


def xyah(x: float, y: float, aspect: float, height: float) -> NDArray[np.float64]:
    return np.array([x, y, aspect, height])


measurements = st.builds(
    xyah,
    centre,
    centre,
    st.floats(min_value=0.2, max_value=2.0),
    st.floats(min_value=20.0, max_value=700.0),
)
elapsed = st.floats(min_value=1e-3, max_value=0.5)
operations = st.lists(st.one_of(elapsed, measurements), max_size=8)


def reachable(first: NDArray[np.float64], steps: list[float | NDArray[np.float64]]) -> MotionState:
    """A state the tracker can actually hold: initiated, then predicted and updated in any order."""
    state = initiate(first[None, :])
    for step in steps:
        state = update(state, step[None, :]) if isinstance(step, np.ndarray) else predict(state, step)
    return state


def bytetrack_one_frame(
    mean: NDArray[np.float64], covariance: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """ByteTrack's `KalmanFilter.predict` with its fixed `dt = 1`, transcribed."""
    motion = np.eye(8)
    motion[:4, 4:] = np.eye(4)
    h = mean[3]
    noise = np.diag(np.square([WP * h, WP * h, 1e-2, WP * h, WV * h, WV * h, 1e-5, WV * h]))
    return motion @ mean, motion @ covariance @ motion.T + noise


def bytetrack_update(
    mean: NDArray[np.float64], covariance: NDArray[np.float64], measurement: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """ByteTrack's `KalmanFilter.update` (`project` + gain), transcribed with an explicit inverse."""
    h = mean[3]
    projected = covariance[:4, :4] + np.diag(np.square([WP * h, WP * h, 1e-1, WP * h]))
    gain = covariance[:, :4] @ np.linalg.inv(projected)
    return mean + gain @ (measurement - mean[:4]), covariance - gain @ projected @ gain.T


@given(measurements, operations, elapsed)
def test_predicting_forward_grows_the_covariance(
    first: NDArray[np.float64], steps: list[float | NDArray[np.float64]], dt: float
) -> None:
    state = reachable(first, steps)

    predicted = predict(state, dt)

    assert np.trace(predicted.covariance[0]) > np.trace(state.covariance[0])
    assert np.all(np.diag(predicted.covariance[0]) >= np.diag(state.covariance[0]))


@given(measurements, operations)
def test_predicting_by_zero_seconds_changes_nothing(
    first: NDArray[np.float64], steps: list[float | NDArray[np.float64]]
) -> None:
    state = reachable(first, steps)

    predicted = predict(state, 0.0)

    np.testing.assert_array_equal(predicted.mean, state.mean)
    np.testing.assert_array_equal(predicted.covariance, state.covariance)


@pytest.mark.parametrize("dt", [-1e-9, -1.0, float("nan"), float("inf")])
def test_predicting_backwards_or_by_a_non_finite_time_is_refused(dt: float) -> None:
    with pytest.raises(InvalidValueError):
        predict(initiate(BOX[None, :]), dt)


@given(measurements, operations, measurements)
def test_a_measurement_shrinks_the_covariance_and_keeps_it_symmetric(
    first: NDArray[np.float64], steps: list[float | NDArray[np.float64]], measured: NDArray[np.float64]
) -> None:
    state = reachable(first, steps)

    updated = update(state, measured[None, :])

    shrink = state.covariance[0] - updated.covariance[0]
    assert np.linalg.eigvalsh((shrink + shrink.T) / 2).min() >= -1e-9 * np.abs(state.covariance).max()
    assert np.trace(updated.covariance[0]) < np.trace(state.covariance[0])
    np.testing.assert_array_equal(updated.covariance[0], updated.covariance[0].T)


def test_a_static_box_measured_again_and_again_is_converged_on_with_no_velocity() -> None:
    state = initiate((BOX + np.array([20.0, -15.0, 0.05, 10.0]))[None, :])

    for _ in range(100):
        state = update(predict(state, REFERENCE_PERIOD), BOX[None, :])

    np.testing.assert_allclose(state.mean[0, :4], BOX, atol=1e-3)
    np.testing.assert_allclose(state.mean[0, 4:], 0.0, atol=1e-3)


def test_a_box_moving_at_constant_velocity_is_predicted_after_a_few_steps() -> None:
    velocity = np.array([3.0, 1.0, 0.0, 0.0])  # pixels per frame
    position = BOX.copy()
    state = initiate(position[None, :])
    error = np.inf

    for _ in range(30):
        position = position + velocity
        state = predict(state, REFERENCE_PERIOD)
        error = np.abs(state.mean[0, :4] - position).max()
        state = update(state, position[None, :])

    assert error < 0.1
    np.testing.assert_allclose(state.mean[0, 4:], velocity, atol=0.05)


@given(measurements, operations)
def test_one_reference_period_is_exactly_bytetracks_one_frame_step(
    first: NDArray[np.float64], steps: list[float | NDArray[np.float64]]
) -> None:
    state = reachable(first, steps)

    predicted = predict(state, REFERENCE_PERIOD)

    mean, covariance = bytetrack_one_frame(state.mean[0], state.covariance[0])
    np.testing.assert_allclose(predicted.mean[0], mean, rtol=1e-12)
    np.testing.assert_allclose(predicted.covariance[0], covariance, rtol=1e-9, atol=1e-12)


@given(measurements, operations, measurements)
def test_an_update_is_bytetracks_update(
    first: NDArray[np.float64], steps: list[float | NDArray[np.float64]], measured: NDArray[np.float64]
) -> None:
    state = reachable(first, steps)

    updated = update(state, measured[None, :])

    mean, covariance = bytetrack_update(state.mean[0], state.covariance[0], measured)
    np.testing.assert_allclose(updated.mean[0], mean, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(updated.covariance[0], covariance, rtol=1e-7, atol=1e-9)


def test_the_mean_advances_by_velocity_times_elapsed_reference_periods() -> None:
    state = MotionState(np.array([[*BOX, 3.0, -2.0, 0.01, 1.0]]), initiate(BOX[None, :]).covariance)

    two_frames = predict(state, 2 * REFERENCE_PERIOD)

    np.testing.assert_allclose(two_frames.mean[0, :4], BOX + 2 * np.array([3.0, -2.0, 0.01, 1.0]))
    np.testing.assert_array_equal(two_frames.mean[0, 4:], state.mean[0, 4:])
    assert REFERENCE_PERIOD == 1 / 30


def test_initiating_puts_the_box_in_the_mean_exactly_with_zero_velocity_and_bytetracks_spread() -> None:
    boxes = np.array([BOX, [10.0, 20.0, 1.2, 40.0]])

    state = initiate(boxes)

    np.testing.assert_array_equal(state.mean, np.hstack([boxes, np.zeros((2, 4))]))
    h = BOX[3]
    spread = np.square(
        [2 * WP * h, 2 * WP * h, 1e-2, 2 * WP * h, 10 * WV * h, 10 * WV * h, 1e-5, 10 * WV * h]
    )
    np.testing.assert_allclose(state.covariance[0], np.diag(spread))


def test_the_inputs_are_never_modified() -> None:
    boxes = BOX[None, :].copy()
    state = initiate(boxes)
    mean, covariance = state.mean.copy(), state.covariance.copy()

    update(predict(state, 0.1), boxes + 5.0)

    np.testing.assert_array_equal(boxes, BOX[None, :])
    np.testing.assert_array_equal(state.mean, mean)
    np.testing.assert_array_equal(state.covariance, covariance)


@pytest.mark.parametrize(
    ("mean_shape", "covariance_shape"),
    [((1, 8), (2, 8, 8)), ((1, 4), (1, 4, 4)), ((8,), (1, 8, 8)), ((1, 8), (1, 8, 4))],
)
def test_a_motion_state_refuses_mismatched_shapes(
    mean_shape: tuple[int, ...], covariance_shape: tuple[int, ...]
) -> None:
    with pytest.raises(InvalidValueError):
        MotionState(np.zeros(mean_shape), np.zeros(covariance_shape))


def test_a_measurement_per_state_is_required() -> None:
    with pytest.raises(InvalidValueError):
        update(initiate(np.vstack([BOX, BOX])), BOX[None, :])
