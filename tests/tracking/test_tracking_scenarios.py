"""TRK-01..08: people followed through synthetic detection sequences by the ByteTracker."""

from vultus.shared.domain import BoundingBox
from vultus.tracking.domain import ByteTracker, Detection

from .scenarios import FRAME, follow, jittered, times, walking

STANDING = BoundingBox(300, 100, 380, 300)


def test_a_person_standing_still_keeps_one_id_with_this_steps_box_and_score() -> None:  # TRK-01
    tracker = ByteTracker()

    for step in range(10):
        assert [
            (t.track_id, t.box, t.score) for t in tracker.update([Detection(STANDING, 0.9)], step * FRAME)
        ] == [(1, STANDING, 0.9)]


def test_two_people_crossing_keep_their_own_ids() -> None:  # TRK-02
    at = times(range(41))
    people = {
        # nearer, taller, walking right at 300 px/s; the other walks left: they overlap around frame 20
        "left": walking(BoundingBox(100, 100, 220, 340), (300.0, 0.0), at),
        "right": walking(BoundingBox(500, 120, 600, 320), (-300.0, 0.0), at),
    }

    ids = follow(ByteTracker(), people, at)

    assert ids == {"left": [1] * 41, "right": [2] * 41}


def test_a_person_missing_one_frame_is_not_reported_then_and_comes_back_with_the_same_id() -> None:  # TRK-03
    at = times(range(10))
    path = walking(STANDING, (150.0, 0.0), at)
    path[5] = None

    ids = follow(ByteTracker(), {"walker": path}, at)

    assert ids["walker"] == [1, 1, 1, 1, 1, None, 1, 1, 1, 1]


def test_a_person_hidden_for_half_a_second_gets_their_id_back_where_their_motion_leads() -> None:  # TRK-03
    at = times(range(40))
    path = walking(STANDING, (150.0, 0.0), at)  # 5 px a frame: 75 px further on after the 15 hidden frames
    path[10:25] = [None] * 15

    ids = follow(ByteTracker(), {"walker": path}, at)

    assert ids["walker"] == [1] * 10 + [None] * 15 + [1] * 15


def test_a_person_gone_for_longer_than_the_buffer_comes_back_with_a_new_id() -> None:  # TRK-04
    at = times(range(50))
    path: list[BoundingBox | None] = [STANDING] * 50
    path[5:42] = [None] * 37  # last seen at frame 4, back at frame 42: 38 frames = 1.27 s later

    ids = follow(ByteTracker(), {"returning": path}, at)

    assert ids["returning"] == [1] * 5 + [None] * 37 + [None] + [2] * 7  # confirmed again on its 2nd hit


def test_a_jittering_box_is_one_person() -> None:  # TRK-05
    path = jittered(STANDING, 4.0, 90)

    ids = follow(ByteTracker(), {"fidgeting": path}, times(range(90)))

    assert ids["fidgeting"] == [1] * 90


def test_dropped_frames_widen_the_step_not_the_id() -> None:  # TRK-06
    frames = [*range(10), *range(16, 20), *range(26, 30)]  # 5 frames dropped twice
    at = times(frames)
    # 60 px wide at 300 px/s: a 6-frame gap moves the box 60 px; a one-frame prediction would miss it
    path = walking(BoundingBox(100, 100, 160, 260), (300.0, 0.0), at)

    ids = follow(ByteTracker(), {"runner": path}, at)

    assert ids["runner"] == [1] * len(frames)


def test_a_newcomer_is_reported_from_its_second_step_and_a_one_frame_ghost_never() -> None:  # TRK-07
    at = times(range(6))
    ghost: list[BoundingBox | None] = [None, BoundingBox(600, 50, 660, 200), None, None, None, None]
    newcomer: list[BoundingBox | None] = [None, None, None, BoundingBox(800, 50, 860, 200)] + [
        BoundingBox(802, 50, 862, 200)
    ] * 2

    ids = follow(ByteTracker(), {"first": [STANDING] * 6, "ghost": ghost, "newcomer": newcomer}, at)

    assert ids == {
        "first": [1] * 6,
        "ghost": [None] * 6,
        "newcomer": [None, None, None, None, 2, 2],
    }


def test_on_the_first_step_everyone_scoring_at_least_point_six_is_reported_at_once() -> None:  # TRK-08
    boxes = [BoundingBox(100 * i, 0, 100 * i + 80, 200) for i in range(4)]
    scores = [0.9, 0.7, 0.6, 0.59]

    tracks = ByteTracker().update(
        [Detection(box, score) for box, score in zip(boxes, scores, strict=True)], 0.0
    )

    assert [(t.track_id, t.box) for t in tracks] == [(1, boxes[0]), (2, boxes[1]), (3, boxes[2])]
