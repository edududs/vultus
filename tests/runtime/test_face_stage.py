"""SCN-02: the face stage attaches each person's face (and landmarks) and counts the faces nobody got."""

import numpy as np

from tests.fakes import FixedFaceLandmarker, ScriptedFaceDetector
from vultus.face.domain import Face, FaceLandmarks
from vultus.runtime.application.faces import FaceStage
from vultus.shared.domain import (
    BoundingBox,
    Expression,
    ExpressionReading,
    FaceObservation,
    Frame,
    PersonObservation,
)

LEFT = PersonObservation(7, BoundingBox(0, 0, 200, 600), None)
RIGHT = PersonObservation(3, BoundingBox(400, 0, 600, 600), None)
LEFT_FACE = Face(BoundingBox(80, 30, 120, 80), 0.95, np.zeros((5, 2), dtype=np.float32))
RIGHT_FACE = Face(BoundingBox(480, 30, 520, 80), 0.93, np.zeros((5, 2), dtype=np.float32))
STRAY_FACE = Face(BoundingBox(300, 30, 340, 80), 0.91, np.zeros((5, 2), dtype=np.float32))  # between them
POINTS = FaceLandmarks(np.ones((478, 2), dtype=np.float32))


def frame(index: int = 0) -> Frame:
    return Frame(index, index / 30, np.zeros((600, 640, 3), dtype=np.uint8))


def test_each_person_gets_their_own_face_in_the_same_order() -> None:
    stage = FaceStage(ScriptedFaceDetector({0: [RIGHT_FACE, LEFT_FACE]}), FixedFaceLandmarker(POINTS))

    left, right = stage.attach(frame(), (LEFT, RIGHT))

    assert (left.track_id, left.box) == (7, LEFT.box)
    assert (right.track_id, right.box) == (3, RIGHT.box)
    assert left.face is not None
    assert right.face is not None
    assert (left.face.box, left.face.expression) == (LEFT_FACE.box, None)
    assert right.face.box == RIGHT_FACE.box
    assert left.face.landmarks is POINTS.points
    assert right.face.landmarks is POINTS.points
    assert stage.dropped_faces == 0


def test_only_assigned_faces_are_fitted_and_the_rest_are_dropped() -> None:
    landmarker = FixedFaceLandmarker(POINTS)
    stage = FaceStage(ScriptedFaceDetector({0: [STRAY_FACE, LEFT_FACE]}), landmarker)

    left, right = stage.attach(frame(), (LEFT, RIGHT))

    assert left.face is not None
    assert left.face.box == LEFT_FACE.box
    assert right.face is None
    assert landmarker.faces == [LEFT_FACE]
    assert stage.dropped_faces == 1


def test_without_a_landmarker_faces_carry_no_landmarks() -> None:
    (left,) = FaceStage(ScriptedFaceDetector({0: [LEFT_FACE]}), None).attach(frame(), (LEFT,))

    assert left.face == FaceObservation(LEFT_FACE.box, None)
    assert left.face is not None
    assert left.face.landmarks is None


def test_a_face_without_a_fit_carries_no_landmarks() -> None:
    (left,) = FaceStage(ScriptedFaceDetector({0: [LEFT_FACE]}), FixedFaceLandmarker(None)).attach(
        frame(), (LEFT,)
    )

    assert left.face is not None
    assert left.face.box == LEFT_FACE.box
    assert left.face.landmarks is None


def test_an_upstream_face_is_replaced_by_what_the_stage_sees() -> None:
    reading = ExpressionReading(Expression.HAPPY, 0.9)
    stale = FaceObservation(BoundingBox(1, 1, 5, 5), reading)
    seen = PersonObservation(7, LEFT.box, stale)
    unseen = PersonObservation(3, RIGHT.box, stale)

    left, right = FaceStage(ScriptedFaceDetector({0: [LEFT_FACE]}), None).attach(frame(), (seen, unseen))

    assert left.face == FaceObservation(LEFT_FACE.box, None)
    assert right.face is None


def test_without_people_every_face_is_dropped() -> None:
    stage = FaceStage(ScriptedFaceDetector({0: [LEFT_FACE, RIGHT_FACE]}), FixedFaceLandmarker(POINTS))

    assert stage.attach(frame(), ()) == ()
    assert stage.dropped_faces == 2


def test_dropped_faces_add_up_across_frames() -> None:
    detector = ScriptedFaceDetector({0: [STRAY_FACE, LEFT_FACE], 1: [STRAY_FACE, RIGHT_FACE, LEFT_FACE]})
    stage = FaceStage(detector, None)

    stage.attach(frame(0), (LEFT,))
    stage.attach(frame(1), (LEFT,))

    assert stage.dropped_faces == 3


def test_faces_are_detected_once_per_frame_whatever_the_number_of_people() -> None:
    detector = ScriptedFaceDetector({0: [LEFT_FACE, RIGHT_FACE]})
    stage = FaceStage(detector, FixedFaceLandmarker(POINTS))

    stage.attach(frame(0), (LEFT, RIGHT))
    stage.attach(frame(1), ())

    assert detector.calls == 2
