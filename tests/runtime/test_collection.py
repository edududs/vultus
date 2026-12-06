"""COL-01..04, COL-08 and the outcomes behind TAK-03: the guided take, driven by scripted frames."""

import numpy as np
import pytest

from tests.fakes import ListFrameSource, RecordingTakeWriter, ScriptedCueDisplay, ScriptedFaceDetector
from vultus.face.domain import Face
from vultus.learning.domain import CUE_HINTS, CollectPlan, PlanSettings, SamplerSettings, SparseSampler
from vultus.runtime.application.collection import CollectionResult, CollectOutcome, GuidedCollection, largest
from vultus.shared.domain import BoundingBox, Expression, Frame

SETTINGS = PlanSettings(
    start_delay=1.0, cue_seconds=1.0, capture_seconds=2.0, expressions=(Expression.HAPPY, Expression.SAD)
)
"""[0, 1) ready · [1, 2) cue happy · [2, 4) capture happy · [4, 5) cue sad · [5, 7) capture sad · 7 done."""
KEEP_ALL = SamplerSettings(min_interval=0.0, min_change=0.0)
FIRST_TIMESTAMP = 10.0
KEYPOINTS = np.array([[12, 14], [24, 14], [18, 20], [13, 26], [23, 26]], dtype=np.float32)


def frames(count: int, step: float = 0.5) -> list[Frame]:
    return [
        Frame(i, FIRST_TIMESTAMP + i * step, np.full((48, 64, 3), 40 + i, dtype=np.uint8))
        for i in range(count)
    ]


def face(box: BoundingBox, score: float = 0.9) -> Face:
    return Face(box, score, KEYPOINTS.copy())


FACE = face(BoundingBox(8, 8, 32, 32))


def collect(
    count: int,
    *,
    by_frame: dict[int, list[Face]] | None = None,
    sampler: SamplerSettings = KEEP_ALL,
    stop_after: int | None = None,
) -> tuple[CollectionResult, RecordingTakeWriter, ScriptedCueDisplay]:
    writer, display = RecordingTakeWriter(), ScriptedCueDisplay(stop_after)
    scripted = by_frame if by_frame is not None else {i: [FACE] for i in range(count)}
    loop = GuidedCollection(
        source=ListFrameSource(frames(count)),
        detector=ScriptedFaceDetector(scripted),
        writer=writer,
        display=display,
        plan=CollectPlan(SETTINGS),
        sampler=SparseSampler(sampler),
    )
    return loop.run(), writer, display


def test_a_full_plan_keeps_faces_only_while_capturing_labelled_by_the_phase() -> None:
    result, writer, display = collect(20)

    assert result.outcome is CollectOutcome.COMPLETED
    assert [(index, kept.expression) for index, kept in writer.added] == [
        (4, Expression.HAPPY),
        (5, Expression.HAPPY),
        (6, Expression.HAPPY),
        (7, Expression.HAPPY),
        (10, Expression.SAD),
        (11, Expression.SAD),
        (12, Expression.SAD),
        (13, Expression.SAD),
    ]
    assert [kept.seconds for _, kept in writer.added] == [0.0, 0.5, 1.0, 1.5] * 2  # since its capture began
    assert [index for index, _ in display.shown] == list(range(14))  # frame 14 is at 7 s: done, not shown
    assert writer.finished is None
    assert writer.discarded == 0  # the caller finishes or discards, never the loop


def test_the_kept_face_carries_the_detector_box_score_and_keypoints() -> None:
    _, writer, _ = collect(20)
    kept = writer.added[0][1]
    assert kept.box == FACE.box
    assert kept.score == pytest.approx(0.9)
    np.testing.assert_array_equal(kept.keypoints, KEYPOINTS)


def test_the_summary_reports_settings_resolution_and_frame_counts() -> None:
    two = [face(BoundingBox(1, 1, 5, 5)), FACE]
    loop_faces = {i: [FACE] for i in range(20)} | {3: two, 9: two}
    result, _, _ = collect(20, by_frame=loop_faces)
    summary = result.summary
    assert summary.plan == SETTINGS
    assert summary.sampler == KEEP_ALL
    assert summary.resolution == (64, 48)
    assert summary.frames_seen == 14
    assert summary.frames_with_several_faces == 2


def test_the_largest_face_is_kept_the_first_of_equals() -> None:
    small, big = face(BoundingBox(0, 0, 10, 10), 0.99), face(BoundingBox(20, 10, 50, 40), 0.91)
    twin = face(BoundingBox(30, 10, 60, 40), 0.95)
    _, writer, _ = collect(20, by_frame={4: [small, big, twin]})
    assert len(writer.added) == 1
    assert writer.added[0][1].box == big.box  # identity, not only the count (L-003)
    assert largest([]) is None
    assert largest([twin, big]) is twin


def test_the_real_sampler_drops_near_duplicates() -> None:
    same = [Frame(i, i * 0.5, np.zeros((48, 64, 3), dtype=np.uint8)) for i in range(20)]
    writer, display = RecordingTakeWriter(), ScriptedCueDisplay()
    GuidedCollection(
        source=ListFrameSource(same),
        detector=ScriptedFaceDetector({i: [FACE] for i in range(20)}),
        writer=writer,
        display=display,
        plan=CollectPlan(SETTINGS),
        sampler=SparseSampler(SamplerSettings()),
    ).run()
    assert [index for index, _ in writer.added] == [4]  # identical frames: only the take's first face


def test_a_face_at_the_frame_corner_is_kept() -> None:
    corner = face(BoundingBox(0, 0, 40, 20))  # its square reaches above the frame: replicate border (L-001)
    _, writer, _ = collect(20, by_frame={5: [corner]})
    assert [kept.box for _, kept in writer.added] == [corner.box]


def test_a_stop_from_the_window_ends_the_take_at_once() -> None:
    result, writer, display = collect(20, stop_after=6)
    assert result.outcome is CollectOutcome.STOPPED
    assert len(display.shown) == 6
    assert [index for index, _ in writer.added] == [4, 5]  # nothing after the frame that stopped it


def test_a_source_that_runs_dry_ends_the_take_unfinished() -> None:
    result, writer, _ = collect(8)  # frames up to 3.5 s: the plan needs 7 s
    assert result.outcome is CollectOutcome.SOURCE_ENDED
    assert len(writer.added) == 4
    assert result.summary.frames_seen == 8


def test_no_frame_at_all() -> None:
    writer, display = RecordingTakeWriter(), ScriptedCueDisplay()
    result = GuidedCollection(
        source=ListFrameSource([]),
        detector=ScriptedFaceDetector({}),
        writer=writer,
        display=display,
        plan=CollectPlan(SETTINGS),
        sampler=SparseSampler(KEEP_ALL),
    ).run()
    assert result.outcome is CollectOutcome.SOURCE_ENDED
    assert result.summary.resolution is None
    assert result.summary.frames_seen == 0


def test_the_cue_shows_phase_expression_hint_time_left_and_kept_faces() -> None:
    _, _, display = collect(20)
    cues = dict(display.shown)

    ready = cues[1]
    assert (ready.phase, ready.title, ready.step) == ("get ready", "get ready", (0, 2))
    assert ready.seconds_left == pytest.approx(0.5)

    cue = cues[2]
    assert (cue.phase, cue.title, cue.hint, cue.step, cue.kept) == (
        "cue",
        "HAPPY",
        CUE_HINTS[Expression.HAPPY],
        (1, 2),
        0,
    )
    assert cue.face == FACE.box
    assert not cue.kept_now

    capture = cues[5]
    assert (capture.phase, capture.hint, capture.kept, capture.kept_now) == (
        "capture",
        "start subtle, end strong - move your head a little",
        2,
        True,
    )
    assert capture.seconds_left == pytest.approx(1.5)
    assert capture.progress == pytest.approx(0.25)
    assert cues[10].step == (2, 2)
    assert cues[10].kept == 1


def test_the_cue_shows_no_face_when_there_is_none() -> None:
    _, _, display = collect(20, by_frame={})
    assert all(cue.face is None and not cue.kept_now for _, cue in display.shown)
