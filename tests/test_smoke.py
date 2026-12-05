"""Fakes for every port wired through one trivial loop: the contracts fit together."""

from collections.abc import Callable

import numpy as np

from tests.fakes import (
    ConstantExpressionClassifier,
    ListFrameSource,
    RecordingEventSink,
    RecordingFrameSink,
    ScriptedFaceDetector,
    ScriptedPersonDetector,
    SequentialTracker,
)
from vultus.face.application.ports import ExpressionClassifier, FaceDetector
from vultus.face.domain import Face
from vultus.runtime.application.sequential import SequentialPipelineRunner
from vultus.shared.domain import (
    BoundingBox,
    Expression,
    ExpressionReading,
    FaceObservation,
    Frame,
    PersonObservation,
    SceneAnalysis,
)
from vultus.tracking.application.ports import PersonDetector, Tracker
from vultus.tracking.domain import Detection

LEFT = BoundingBox(0, 0, 50, 100)
RIGHT = BoundingBox(60, 0, 110, 100)
LEFT_FACE = Face(BoundingBox(10, 5, 40, 35), 0.9, np.zeros((5, 2), dtype=np.float32))


def frames(count: int) -> list[Frame]:
    return [Frame(index, index / 30, np.zeros((100, 120, 3), dtype=np.uint8)) for index in range(count)]


def analyzer(
    people: PersonDetector, tracker: Tracker, faces: FaceDetector, classifier: ExpressionClassifier
) -> Callable[[Frame], SceneAnalysis]:
    def analyze(frame: Frame) -> SceneAnalysis:
        tracks = tracker.update(people.detect(frame), frame.timestamp)
        found = faces.detect(frame)
        readings = classifier.classify(frame, found)
        observed = (
            FaceObservation(f.box, ExpressionReading(p.top, p.confidence))
            for f, p in zip(found, readings, strict=True)
        )
        # Trivial association for the smoke test: the n-th face belongs to the n-th track.
        face_by_track = dict(zip((t.track_id for t in tracks), observed, strict=False))
        people_seen = tuple(
            PersonObservation(t.track_id, t.box, face_by_track.get(t.track_id)) for t in tracks
        )
        return SceneAnalysis(frame.index, frame.timestamp, people_seen)

    return analyze


ANALYZE = analyzer(
    ScriptedPersonDetector({0: [Detection(LEFT, 0.9)], 1: [Detection(LEFT, 0.8), Detection(RIGHT, 0.7)]}),
    SequentialTracker(),
    ScriptedFaceDetector({0: [LEFT_FACE], 1: [LEFT_FACE]}),
    ConstantExpressionClassifier(Expression.HAPPY),
)


def test_every_frame_flows_from_the_source_through_the_analysis_to_every_sink_in_order() -> None:
    source = ListFrameSource(frames(3))
    window, recording, events = RecordingFrameSink(), RecordingFrameSink(), RecordingEventSink()
    ticks = iter([10.0, 10.5])

    stats = SequentialPipelineRunner(clock=lambda: next(ticks)).run(
        source, ANALYZE, frame_sinks=[window, recording], event_sinks=[events]
    )

    assert (stats.frames, stats.duration_s) == (3, 0.5)
    assert [a.frame_index for a in events.emitted] == [0, 1, 2]
    assert [len(a.people) for a in events.emitted] == [1, 2, 0]
    assert events.emitted[0].people[0] == PersonObservation(
        1, LEFT, FaceObservation(LEFT_FACE.box, ExpressionReading(Expression.HAPPY, 1.0))
    )
    for sink in (window, recording):
        assert [(f.index, a) for f, a in sink.shown] == [(a.frame_index, a) for a in events.emitted]


def test_a_frame_sink_returning_stop_ends_the_run_and_nothing_is_closed_by_the_runner() -> None:
    source = ListFrameSource(frames(5))
    window, events = RecordingFrameSink(stop_after=2), RecordingEventSink()

    stats = SequentialPipelineRunner().run(source, ANALYZE, frame_sinks=[window], event_sinks=[events])

    assert stats.frames == 2
    assert [a.frame_index for a in events.emitted] == [0, 1]
    next_frame = source.read()
    assert next_frame is not None
    assert next_frame.index == 2
    assert not source.closed
    assert not window.closed
    assert not events.closed
