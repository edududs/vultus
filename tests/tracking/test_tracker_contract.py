"""CON-01: one `Tracker` contract run against the fake and the ByteTracker."""

from collections.abc import Callable

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tests.fakes import BoxKeyedTracker
from vultus.shared.domain import BoundingBox
from vultus.tracking.application.ports import Tracker
from vultus.tracking.domain import ByteTracker, Detection

from .scenarios import follow, times

LEFT = BoundingBox(50, 100, 150, 300)
RIGHT = BoundingBox(900, 100, 1000, 300)


def at(x: float, y: float, score: float) -> Detection:
    return Detection(BoundingBox(x, y, x + 80, y + 160), score)


detections = st.builds(
    at,
    st.floats(min_value=0, max_value=600),
    st.floats(min_value=0, max_value=300),
    st.floats(min_value=0, max_value=1),
)
steps = st.lists(st.lists(detections, max_size=6), min_size=1, max_size=8)


class TrackerContract:
    """What every tracker promises (the `Tracker` port)."""

    def new_tracker(self) -> Tracker:
        raise NotImplementedError

    def test_a_step_without_detections_returns_nothing(self) -> None:
        assert list(self.new_tracker().update([], 0.0)) == []

    def test_a_still_person_keeps_one_id_from_the_first_step(self) -> None:
        ids = follow(self.new_tracker(), {"still": [LEFT] * 10}, times(range(10)))

        assert ids["still"] == [ids["still"][0]] * 10
        assert ids["still"][0] is not None

    def test_two_people_far_apart_get_distinct_ids(self) -> None:
        ids = follow(self.new_tracker(), {"left": [LEFT] * 5, "right": [RIGHT] * 5}, times(range(5)))

        assert all(a != b for a, b in zip(ids["left"], ids["right"], strict=True))

    def test_an_id_that_left_is_never_given_to_someone_new_elsewhere(self) -> None:
        tracker = self.new_tracker()
        first = follow(tracker, {"left": [LEFT] * 5}, times(range(5)))["left"]

        later = follow(tracker, {"right": [RIGHT] * 5}, [5.0 + step / 30 for step in range(5)])["right"]

        assert set(first).isdisjoint(set(later))


class TestBoxKeyedTrackerContract(TrackerContract):
    def new_tracker(self) -> Tracker:
        return BoxKeyedTracker()


class TestByteTrackerContract(TrackerContract):
    def new_tracker(self) -> Tracker:
        return ByteTracker()


SUBJECTS: list[Callable[[], Tracker]] = [BoxKeyedTracker, ByteTracker]
"""The same subjects as the classes above, for the one property Hypothesis must run from a plain function
(an inherited `@given` method trips its `differing_executors` check)."""


@pytest.mark.parametrize("new_tracker", SUBJECTS, ids=["fake", "bytetrack"])
@given(steps)
def test_every_step_has_distinct_ids_from_one_and_no_more_tracks_than_detections(
    new_tracker: Callable[[], Tracker], sequence: list[list[Detection]]
) -> None:
    tracker = new_tracker()

    for step, found in enumerate(sequence):
        ids = [track.track_id for track in tracker.update(found, step / 30)]
        assert len(ids) == len(set(ids)) <= len(found)
        assert all(track_id >= 1 for track_id in ids)
