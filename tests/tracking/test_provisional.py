"""TRK-01: provisional per-frame IDs, left to right, until ByteTrack (M3)."""

from hypothesis import given
from hypothesis import strategies as st

from vultus.shared.domain import BoundingBox
from vultus.tracking.domain import Detection, provisional_tracks


def at(x: float, y: float = 0.0, score: float = 0.9) -> Detection:
    return Detection(BoundingBox(x, y, x + 10, y + 10), score)


def test_ids_follow_the_box_centres_from_left_to_right() -> None:
    right, left, middle = at(500), at(100), at(300)

    tracks = provisional_tracks([right, left, middle])

    assert {(t.track_id, t.box) for t in tracks} == {(1, left.box), (2, middle.box), (3, right.box)}


def test_boxes_at_the_same_x_are_numbered_top_to_bottom() -> None:
    low, high = at(100, y=300), at(100, y=50)

    tracks = provisional_tracks([low, high])

    assert {(t.track_id, t.box) for t in tracks} == {(1, high.box), (2, low.box)}


def test_each_track_keeps_its_detections_score() -> None:
    [track] = provisional_tracks([at(10, score=0.73)])

    assert track.score == 0.73


@given(st.lists(st.tuples(st.floats(0, 1000), st.floats(0, 1000), st.floats(0, 1)), max_size=10))
def test_ids_are_one_to_n_and_every_detection_is_kept_once(boxes: list[tuple[float, float, float]]) -> None:
    detections = [at(x, y, score) for x, y, score in boxes]

    tracks = provisional_tracks(detections)

    assert sorted(t.track_id for t in tracks) == list(range(1, len(detections) + 1))
    assert sorted((t.box.x1, t.box.y1, t.score) for t in tracks) == sorted(
        (d.box.x1, d.box.y1, d.score) for d in detections
    )
