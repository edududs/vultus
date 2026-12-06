"""BYT-01..08 and the tracker's edge cases: two-stage association, lifecycle, config and timestamps."""

import math
import warnings
from collections.abc import Sequence

import numpy as np
import pytest

from vultus.shared.domain import BoundingBox, InvalidValueError
from vultus.tracking.domain import ByteTrackConfig, ByteTracker, Detection, Track

FRAME = 1 / 30
A = BoundingBox(0, 0, 100, 100)
"""A still person: Kalman predicts exactly this box again, so IoUs against it are exact."""
FAR = BoundingBox(500, 0, 600, 100)


def inside_a(height: float) -> BoundingBox:
    """A box inside `A` whose IoU with `A` is exactly `height / 100`."""
    return BoundingBox(0, 0, 100, height)


def run(tracker: ByteTracker, steps: Sequence[Sequence[Detection]], start: float = 0.0) -> list[list[int]]:
    """The IDs returned at each step, one step per frame at 30 FPS."""
    return [[t.track_id for t in tracker.update(step, start + i * FRAME)] for i, step in enumerate(steps)]


def confirmed_at_a() -> ByteTracker:
    """A tracker whose first step confirmed one person at `A` with ID 1."""
    tracker = ByteTracker()
    assert tracker.update([Detection(A, 0.9)], 0.0) == (Track(1, A, 0.9),)
    return tracker


# --- config -----------------------------------------------------------------------------------------


def test_the_defaults_are_bytetracks() -> None:
    config = ByteTrackConfig()

    assert (config.high_threshold, config.low_threshold, config.new_track_threshold) == (0.5, 0.1, 0.6)
    assert (config.first_min_iou, config.second_min_iou, config.tentative_min_iou) == (0.2, 0.5, 0.3)
    assert (config.confirm_hits, config.lost_seconds) == (2, 1.0)
    assert ByteTracker().config == config


@pytest.mark.parametrize(
    "changes",
    [
        {"low_threshold": 0.5},  # low == high
        {"low_threshold": 0.6},  # low > high
        {"new_track_threshold": 0.4},  # new < high
        {"high_threshold": 1.1, "new_track_threshold": 1.2},
        {"low_threshold": -0.1},
        {"low_threshold": math.nan},
        {"first_min_iou": 0.0},
        {"second_min_iou": 1.1},
        {"tentative_min_iou": math.nan},
        {"confirm_hits": 0},
        {"lost_seconds": -1.0},
        {"lost_seconds": math.inf},
        {"lost_seconds": math.nan},
    ],
)
def test_an_inconsistent_config_is_refused(changes: dict[str, float]) -> None:
    with pytest.raises(InvalidValueError):
        ByteTrackConfig(**changes)  # pyright: ignore[reportArgumentType]


def test_new_track_may_equal_high_and_zero_seconds_of_buffer_is_allowed() -> None:
    config = ByteTrackConfig(new_track_threshold=0.5, lost_seconds=0.0)

    assert (config.new_track_threshold, config.lost_seconds) == (0.5, 0.0)


# --- score bands ------------------------------------------------------------------------------------


def test_a_low_score_detection_keeps_a_confirmed_person_with_its_low_score() -> None:  # BYT-01
    tracker = confirmed_at_a()

    for step in range(1, 4):
        assert tracker.update([Detection(A, 0.3)], step * FRAME) == (Track(1, A, 0.3),)


def test_low_score_detections_never_create_a_track_nor_spend_an_id() -> None:  # BYT-02
    tracker = ByteTracker()
    low = [Detection(A, 0.3), Detection(FAR, 0.5)]

    assert run(tracker, [low] * 5) == [[]] * 5
    assert tracker.update([Detection(FAR, 0.9)], 5 * FRAME) == ()
    assert tracker.update([Detection(FAR, 0.9)], 6 * FRAME) == (Track(1, FAR, 0.9),)


@pytest.mark.parametrize(("score", "kept"), [(0.1, False), (math.nextafter(0.1, 1), True)])
def test_a_detection_at_the_low_threshold_is_ignored_and_just_above_is_used(score: float, kept: bool) -> None:  # noqa: FBT001 - pytest parameter
    tracker = confirmed_at_a()  # BYT-03

    returned = tracker.update([Detection(A, score)], FRAME)

    assert returned == ((Track(1, A, score),) if kept else ())


@pytest.mark.parametrize(("score", "born"), [(0.6, True), (math.nextafter(0.6, 0), False)])
def test_a_track_is_born_at_the_new_track_threshold_not_below(score: float, born: bool) -> None:  # BYT-04  # noqa: FBT001 - pytest parameter
    first_step = ByteTracker().update([Detection(A, score)], 0.0)
    later = run(ByteTracker(), [[], [Detection(A, score)], [Detection(A, score)]])

    assert first_step == ((Track(1, A, score),) if born else ())
    assert later == ([[], [], [1]] if born else [[], [], []])


@pytest.mark.parametrize(("score", "matched"), [(0.5, False), (math.nextafter(0.5, 1), True)])
def test_a_score_of_exactly_the_high_threshold_is_low(score: float, matched: bool) -> None:  # noqa: FBT001 - pytest parameter
    tracker = confirmed_at_a()
    between = inside_a(30)  # IoU 0.3: enough for the high stage (0.2), not for the low one (0.5)

    returned = tracker.update([Detection(between, score)], FRAME)

    assert returned == ((Track(1, between, score),) if matched else ())


# --- IoU minimum per stage --------------------------------------------------------------------------


@pytest.mark.parametrize(("height", "matched"), [(20, True), (math.nextafter(20, 0), False)])
def test_the_high_stage_matches_from_an_iou_of_exactly_its_minimum(height: float, matched: bool) -> None:  # noqa: FBT001 - pytest parameter
    tracker = confirmed_at_a()  # BYT-05, first stage 0.2

    returned = tracker.update([Detection(inside_a(height), 0.9)], FRAME)

    assert returned == ((Track(1, inside_a(height), 0.9),) if matched else ())


@pytest.mark.parametrize(("height", "matched"), [(50, True), (math.nextafter(50, 0), False)])
def test_the_low_stage_matches_from_an_iou_of_exactly_its_minimum(height: float, matched: bool) -> None:  # noqa: FBT001 - pytest parameter
    tracker = confirmed_at_a()  # BYT-05, second stage 0.5

    returned = tracker.update([Detection(inside_a(height), 0.3)], FRAME)

    assert returned == ((Track(1, inside_a(height), 0.3),) if matched else ())


@pytest.mark.parametrize(("height", "matched"), [(30, True), (math.nextafter(30, 0), False)])
def test_a_tentative_track_matches_from_an_iou_of_exactly_its_minimum(height: float, matched: bool) -> None:  # noqa: FBT001 - pytest parameter
    tracker = ByteTracker()  # BYT-05, tentative stage 0.3
    tracker.update([], 0.0)
    assert tracker.update([Detection(A, 0.9)], FRAME) == ()

    returned = tracker.update([Detection(inside_a(height), 0.9)], 2 * FRAME)

    assert returned == ((Track(1, inside_a(height), 0.9),) if matched else ())


# --- lifecycle --------------------------------------------------------------------------------------


def test_a_tentative_track_that_misses_one_step_is_dropped_without_spending_an_id() -> None:  # BYT-07
    at_a = [Detection(A, 0.9)]

    assert run(ByteTracker(), [[], at_a, [], at_a, at_a]) == [[], [], [], [], [1]]


def test_a_lost_person_comes_back_on_a_high_detection_only() -> None:  # BYT-08
    tracker = confirmed_at_a()

    assert tracker.update([], FRAME) == ()
    assert tracker.update([Detection(A, 0.3)], 2 * FRAME) == ()
    assert tracker.update([Detection(A, 0.9)], 3 * FRAME) == (Track(1, A, 0.9),)


@pytest.mark.parametrize(("gap", "same_id"), [(1.0, True), (math.nextafter(1.0, 2), False)])
def test_a_person_unseen_for_exactly_the_buffer_keeps_the_id_and_longer_does_not(
    gap: float,
    same_id: bool,  # noqa: FBT001 - pytest parameter
) -> None:
    tracker = confirmed_at_a()
    assert tracker.update([], FRAME) == ()

    back = tracker.update([Detection(A, 0.9)], gap)
    again = tracker.update([Detection(A, 0.9)], gap + FRAME)

    assert back == ((Track(1, A, 0.9),) if same_id else ())
    assert again == (Track(1 if same_id else 2, A, 0.9),)


def test_a_stall_longer_than_the_buffer_keeps_a_person_tracked_up_to_it() -> None:
    tracker = confirmed_at_a()  # no frame for 1.5 s, but the person was seen on the last one

    assert tracker.update([Detection(A, 0.9)], 1.5) == (Track(1, A, 0.9),)


def test_with_no_buffer_a_person_seen_every_step_is_followed_and_one_missed_step_forgets_them() -> None:
    tracker = ByteTracker(ByteTrackConfig(lost_seconds=0.0))
    at_a = [Detection(A, 0.9)]

    assert run(tracker, [at_a] * 5) == [[1]] * 5
    assert run(tracker, [[], at_a, at_a], start=5 * FRAME) == [[], [], [2]]


def test_tracks_report_this_steps_detection_sorted_by_id() -> None:
    tracker = ByteTracker()
    tracker.update([Detection(A, 0.9), Detection(FAR, 0.8)], 0.0)
    nudged_a, nudged_far = BoundingBox(3, 1, 104, 99), BoundingBox(497, 2, 598, 103)

    returned = tracker.update([Detection(nudged_far, 0.7), Detection(nudged_a, 0.95)], FRAME)

    assert returned == (Track(1, nudged_a, 0.95), Track(2, nudged_far, 0.7))


def test_an_empty_step_returns_nothing_and_loses_everyone() -> None:
    tracker = confirmed_at_a()

    assert tracker.update([], FRAME) == ()
    assert tracker.update([Detection(A, 0.3)], 2 * FRAME) == ()  # lost: a low score cannot bring it back


# --- timestamps and degenerate motion ---------------------------------------------------------------


@pytest.mark.parametrize("later", [math.nextafter(0.5, 0), math.nan, math.inf])
def test_a_timestamp_going_back_or_not_finite_is_refused(later: float) -> None:
    tracker = ByteTracker()
    tracker.update([], 0.5)

    with pytest.raises(InvalidValueError):
        tracker.update([], later)


def test_the_same_timestamp_twice_is_accepted() -> None:
    tracker = confirmed_at_a()

    assert tracker.update([Detection(A, 0.9)], 0.0) == (Track(1, A, 0.9),)


def test_a_prediction_that_collapses_matches_nothing_and_raises_nothing() -> None:
    tracker = ByteTracker()
    for step in range(20):  # a person shrinking by 10 px a frame around a fixed centre
        height = 300.0 - 10 * step
        tracker.update(
            [
                Detection(
                    BoundingBox(400 - height / 4, 400 - height / 2, 400 + height / 4, 400 + height / 2), 0.9
                )
            ],
            step * FRAME,
        )
    last = BoundingBox(400 - 27.5, 400 - 55, 400 + 27.5, 400 + 55)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        returned = tracker.update([Detection(last, 0.9)], 19 * FRAME + 0.99)

    assert returned == ()


def test_identical_detections_go_to_distinct_tracks() -> None:
    tracker = ByteTracker()

    first = tracker.update([Detection(A, 0.9), Detection(A, 0.8)], 0.0)
    second = tracker.update([Detection(A, 0.9), Detection(A, 0.8)], FRAME)

    assert [t.track_id for t in first] == [1, 2]
    assert sorted(t.track_id for t in second) == [1, 2]
    assert np.isclose(sum(t.score for t in second), 1.7)
