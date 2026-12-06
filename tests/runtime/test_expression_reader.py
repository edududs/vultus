"""WIR-01, WIR-07, SMO-05 through the face stage: one classification per frame for the faces people got,
smoothed per track id, attached to the right person."""

import numpy as np
import pytest

from tests.fakes import ScriptedExpressionClassifier, ScriptedFaceDetector
from vultus.face.domain import ExpressionSmoother, Face
from vultus.runtime.application.expressions import ExpressionReader
from vultus.runtime.application.faces import FaceStage
from vultus.runtime.domain import ClassifierContractError
from vultus.shared.domain import BoundingBox, Expression, ExpressionReading, Frame, PersonObservation

LEFT = PersonObservation(7, BoundingBox(0, 0, 200, 600), None)
RIGHT = PersonObservation(3, BoundingBox(400, 0, 600, 600), None)
LEFT_FACE = Face(BoundingBox(80, 30, 120, 80), 0.95, np.zeros((5, 2), dtype=np.float32))
RIGHT_FACE = Face(BoundingBox(480, 30, 520, 80), 0.93, np.zeros((5, 2), dtype=np.float32))
STRAY_FACE = Face(BoundingBox(300, 30, 340, 80), 0.91, np.zeros((5, 2), dtype=np.float32))
READS = {LEFT_FACE.box: Expression.SAD, RIGHT_FACE.box: Expression.HAPPY, STRAY_FACE.box: Expression.ANGRY}


def frame(index: int = 0, timestamp: float | None = None) -> Frame:
    return Frame(
        index, index / 30 if timestamp is None else timestamp, np.zeros((600, 640, 3), dtype=np.uint8)
    )


def stage_with(
    faces: dict[int, list[Face]],
    classifier: ScriptedExpressionClassifier,
    smoother: ExpressionSmoother | None = None,
) -> FaceStage:
    return FaceStage(
        ScriptedFaceDetector(faces), None, ExpressionReader(classifier, smoother or ExpressionSmoother())
    )


def test_the_faces_people_got_are_read_in_one_call_in_people_order() -> None:
    """WIR-01: one call per frame, the assigned faces only, in the order of the people."""
    classifier = ScriptedExpressionClassifier(READS)
    stage = stage_with({0: [RIGHT_FACE, STRAY_FACE, LEFT_FACE]}, classifier)

    stage.attach(frame(), (LEFT, RIGHT))

    assert classifier.calls == [[LEFT_FACE, RIGHT_FACE]]


def test_each_reading_lands_on_the_person_whose_face_it_is() -> None:
    """WIR-01: identity, not count (track 7 is sad, track 3 is happy)."""
    stage = stage_with({0: [RIGHT_FACE, LEFT_FACE]}, ScriptedExpressionClassifier(READS))

    left, right = stage.attach(frame(), (LEFT, RIGHT))

    assert left.face is not None
    assert right.face is not None
    assert left.face.expression == ExpressionReading(Expression.SAD, 1.0)
    assert right.face.expression == ExpressionReading(Expression.HAPPY, 1.0)


def test_readings_are_smoothed_per_track_across_frames() -> None:
    """WIR-01 + SMO-02: track 7 sad at t = 1.0, then (another box, same track) happy at t = 1.5: after one
    half-life each weighs one half; the tie reads as the earlier class, happy."""
    moved = Face(BoundingBox(90, 30, 130, 80), 0.95, np.zeros((5, 2), dtype=np.float32))
    classifier = ScriptedExpressionClassifier({LEFT_FACE.box: Expression.SAD, moved.box: Expression.HAPPY})
    stage = stage_with({0: [LEFT_FACE], 1: [moved]}, classifier, ExpressionSmoother(0.5))

    stage.attach(frame(0, 1.0), (LEFT,))
    (left,) = stage.attach(frame(1, 1.5), (LEFT,))

    assert left.face is not None
    assert left.face.expression == ExpressionReading(Expression.HAPPY, 0.5)


def test_a_person_without_a_face_gets_no_face_and_no_reading_but_keeps_their_state() -> None:
    """SMO-05: no stale label; the state waits for the face to come back."""
    smoother = ExpressionSmoother()
    stage = stage_with({0: [LEFT_FACE], 1: []}, ScriptedExpressionClassifier(READS), smoother)
    stage.attach(frame(0), (LEFT,))

    (left,) = stage.attach(frame(1), (LEFT,))

    assert left.face is None
    assert smoother.tracked == {7}


def test_a_frame_without_faces_classifies_nothing_but_forgets_the_tracks_that_left() -> None:
    """SMO-05 through the stage: no call when no face was given; a vanished track loses its state."""
    classifier = ScriptedExpressionClassifier(READS)
    smoother = ExpressionSmoother()
    stage = stage_with({0: [LEFT_FACE, RIGHT_FACE], 1: []}, classifier, smoother)
    stage.attach(frame(0), (LEFT, RIGHT))

    stage.attach(frame(1), (RIGHT,))

    assert len(classifier.calls) == 1
    assert smoother.tracked == {3}


def test_a_classifier_that_answers_the_wrong_number_of_faces_is_an_error() -> None:
    reader = ExpressionReader(ScriptedExpressionClassifier(READS, extra=1), ExpressionSmoother())

    with pytest.raises(ClassifierContractError, match="returned 2 predictions for 1 faces"):
        reader.read(frame(), [(7, LEFT_FACE)], {7})


def test_the_reader_keys_by_track_id_alone() -> None:
    """WIR-07: any tracker's ids work, the reader needs nothing else from it."""
    reader = ExpressionReader(ScriptedExpressionClassifier(READS), ExpressionSmoother())

    readings = reader.read(frame(), [(1001, RIGHT_FACE), (2, LEFT_FACE)], {2, 1001, 55})

    assert readings == {
        1001: ExpressionReading(Expression.HAPPY, 1.0),
        2: ExpressionReading(Expression.SAD, 1.0),
    }
