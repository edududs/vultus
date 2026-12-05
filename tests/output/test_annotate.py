"""OUT-03: the renderer draws whatever the frame's `SceneAnalysis` holds, on its own canvas."""

import numpy as np
from numpy.typing import NDArray

from tests.output.test_frame_sink_contract import nobody_in
from vultus.output.adapters.annotate import FrameAnnotator, draw_fps
from vultus.output.domain import track_colour
from vultus.shared.domain import (
    BoundingBox,
    Expression,
    ExpressionReading,
    FaceObservation,
    Frame,
    PersonObservation,
    SceneAnalysis,
)

PERSON_BOX = BoundingBox(40, 40, 140, 110)
FACE_BOX = BoundingBox(70, 60, 110, 100)


def black_frame(width: int = 160, height: int = 120) -> Frame:
    return Frame(0, 0.0, np.zeros((height, width, 3), dtype=np.uint8))


def scene(track_id: int, expression: ExpressionReading | None, *, face: bool = True) -> SceneAnalysis:
    observed_face = FaceObservation(FACE_BOX, expression) if face else None
    return SceneAnalysis(0, 0.0, (PersonObservation(track_id, PERSON_BOX, observed_face),))


def pixels_of(canvas: NDArray[np.uint8], colour: tuple[int, int, int], rows: slice, cols: slice) -> int:
    return int(np.all(canvas[rows, cols] == colour, axis=-1).sum())


def test_the_frame_image_is_never_drawn_on() -> None:
    frame = black_frame()

    FrameAnnotator().annotate(frame, scene(1, ExpressionReading(Expression.HAPPY, 0.9)))

    assert not frame.image.any()


def test_an_empty_analysis_leaves_the_canvas_equal_to_the_frame() -> None:
    frame = Frame(0, 0.0, np.random.default_rng(0).integers(0, 256, (120, 160, 3), dtype=np.uint8))

    canvas = FrameAnnotator().annotate(frame, nobody_in(frame))

    np.testing.assert_array_equal(canvas, frame.image)


def test_person_and_face_boxes_are_outlined_in_the_track_colour() -> None:
    colour = track_colour(3)

    canvas = FrameAnnotator().annotate(black_frame(), scene(3, None))

    assert tuple(canvas[40, 90]) == colour  # person box, top edge
    assert tuple(canvas[110, 90]) == colour  # person box, bottom edge
    assert tuple(canvas[60, 90]) == colour  # face box, top edge
    assert tuple(canvas[80, 90]) == (0, 0, 0)  # inside the face box: untouched


def test_person_label_is_drawn_above_the_person_box() -> None:
    colour = track_colour(1)

    canvas = FrameAnnotator().annotate(black_frame(), scene(1, None, face=False))

    assert pixels_of(canvas, colour, slice(20, 38), slice(40, 80)) > 0


def test_expression_label_is_drawn_above_the_face_box_only_when_there_is_a_reading() -> None:
    colour = track_colour(1)
    above_face = (slice(45, 58), slice(70, 136))  # clear of the person box edge at x = 140

    without = FrameAnnotator().annotate(black_frame(), scene(1, None)).copy()
    with_reading = FrameAnnotator().annotate(black_frame(), scene(1, ExpressionReading(Expression.SAD, 0.5)))

    assert pixels_of(without, colour, *above_face) == 0
    assert pixels_of(with_reading, colour, *above_face) > 0


def test_canvas_is_reused_across_frames_of_the_same_size() -> None:
    annotator = FrameAnnotator()
    first = annotator.annotate(black_frame(), scene(1, None))
    second = annotator.annotate(black_frame(), nobody_in(black_frame()))
    resized = annotator.annotate(black_frame(320, 240), nobody_in(black_frame(320, 240)))

    assert second is first
    assert not second.any()  # nothing left over from the previous drawing
    assert resized.shape == (240, 320, 3)


def test_fps_overlay_writes_into_the_top_left_corner() -> None:
    corner = (slice(0, 30), slice(0, 100))
    dashes = np.zeros((120, 160, 3), dtype=np.uint8)
    rate = np.zeros((120, 160, 3), dtype=np.uint8)

    draw_fps(dashes, None)
    draw_fps(rate, 29.8)

    assert dashes[corner].any()
    assert not np.array_equal(dashes[corner], rate[corner])
    assert not dashes[60:, :].any()


# Landmarks (SCN-03, SCN-04) ---------------------------------------------------------------------

LANDMARKS = np.array([[85.4, 75.6], [90.0, 80.0], [100.5, 90.2]], dtype=np.float32)
OUTSIDE = np.array([[-3, 50], [-0.6, 50], [160, 50], [50, 120], [50, -1], [1e30, 5]], dtype=np.float32)


def scene_with_landmarks(points: NDArray[np.float32]) -> SceneAnalysis:
    face = FaceObservation(FACE_BOX, None, points)
    return SceneAnalysis(0, 0.0, (PersonObservation(3, PERSON_BOX, face),))


def random_frame() -> Frame:
    return Frame(0, 0.0, np.random.default_rng(5).integers(0, 256, (120, 160, 3), dtype=np.uint8))


def test_landmarks_are_the_m1_drawing_plus_exactly_their_pixels_in_the_track_colour() -> None:
    frame = random_frame()
    expected = FrameAnnotator().annotate(frame, scene(3, None)).copy()
    for x, y in [(85, 76), (90, 80), (100, 90)]:  # round(x), round(y) of LANDMARKS
        expected[y, x] = track_colour(3)

    canvas = FrameAnnotator().annotate(frame, scene_with_landmarks(LANDMARKS))

    np.testing.assert_array_equal(canvas, expected)


def test_landmarks_outside_the_canvas_are_skipped_never_wrapped() -> None:
    frame = random_frame()
    expected = FrameAnnotator().annotate(frame, scene(3, None)).copy()

    canvas = FrameAnnotator().annotate(frame, scene_with_landmarks(OUTSIDE))

    np.testing.assert_array_equal(canvas, expected)


def test_drawing_landmarks_leaves_the_frame_image_alone() -> None:
    frame = random_frame()
    before = frame.image.copy()

    FrameAnnotator().annotate(frame, scene_with_landmarks(LANDMARKS))

    np.testing.assert_array_equal(frame.image, before)


def test_a_face_without_landmarks_is_drawn_as_in_m1() -> None:
    frame = random_frame()
    face = FaceObservation(FACE_BOX, None, None)
    without = SceneAnalysis(0, 0.0, (PersonObservation(3, PERSON_BOX, face),))

    canvas = FrameAnnotator().annotate(frame, without).copy()

    np.testing.assert_array_equal(canvas, FrameAnnotator().annotate(frame, scene(3, None)))
