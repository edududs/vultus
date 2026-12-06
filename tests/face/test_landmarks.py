"""MediaPipe landmarks on a crop around each face (LMK-01..06, MDL-02, MDL-04); the real model is heavy."""

import math
import subprocess
import sys

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from tests.face.real_models import face_frame, model_file, uniform_frame
from tests.fakes import ScriptedFitter
from vultus.face.adapters.landmarks import FACE_LANDMARKER, CroppingFaceLandmarker, mediapipe_landmarker
from vultus.face.adapters.yunet import YUNET, YuNetFaceDetector
from vultus.face.domain import CropRegion, Face, centroid_inside, landmark_crop, to_frame
from vultus.shared.domain import BoundingBox, Frame

FACE_BOX = BoundingBox(100, 100, 140, 160)  # centre (120, 130), longer side 60 -> crop side 90
FACE = Face(FACE_BOX, 0.95, np.zeros((5, 2), dtype=np.float32))
CROP = CropRegion(75, 85, 165, 175)
CENTRED = np.array([[0.4, 0.4], [0.6, 0.6], [0.5, 0.5]], dtype=np.float32)
"""Normalised points whose mean is the crop centre, i.e. the face centre."""


def frame(width: int = 320, height: int = 240) -> Frame:
    return Frame(0, 0.0, np.zeros((height, width, 3), dtype=np.uint8))


@st.composite
def boxes_in_frames(draw: st.DrawFn) -> tuple[BoundingBox, int, int]:
    width = draw(st.integers(8, 2000))
    height = draw(st.integers(8, 2000))
    x1 = draw(st.floats(0, width - 1))
    y1 = draw(st.floats(0, height - 1))
    x2 = draw(st.floats(x1 + 0.5, width))
    y2 = draw(st.floats(y1 + 0.5, height))
    return BoundingBox(x1, y1, x2, y2), width, height


# Crop geometry (LMK-01, LMK-05) ---------------------------------------------------------------------


def test_the_crop_is_the_square_of_one_and_a_half_times_the_longer_side_around_the_face() -> None:
    assert landmark_crop(FACE_BOX, 320, 240) == CROP


def test_a_crop_past_the_frame_edge_is_clipped_not_padded() -> None:
    corner = BoundingBox(0, 0, 40, 40)  # crop square (-10, -10, 50, 50)

    assert landmark_crop(corner, 320, 240) == CropRegion(0, 0, 50, 50)


@given(boxes_in_frames())
def test_the_crop_covers_the_exact_square_within_the_frame_to_the_pixel(
    case: tuple[BoundingBox, int, int],
) -> None:
    box, width, height = case
    cx, cy = box.center
    half = 1.5 * max(box.width, box.height) / 2

    region = landmark_crop(box, width, height)

    if region is None:
        return
    assert 0 <= region.x1 < region.x2 <= width
    assert 0 <= region.y1 < region.y2 <= height
    assert region.x1 == max(0, math.floor(cx - half))
    assert region.y1 == max(0, math.floor(cy - half))
    assert region.x2 == min(width, math.ceil(cx + half))
    assert region.y2 == min(height, math.ceil(cy + half))


@given(boxes_in_frames())
def test_a_crop_under_eight_pixels_on_a_side_is_refused(case: tuple[BoundingBox, int, int]) -> None:
    box, width, height = case
    cx, cy = box.center
    half = 1.5 * max(box.width, box.height) / 2
    clipped_width = min(width, math.ceil(cx + half)) - max(0, math.floor(cx - half))
    clipped_height = min(height, math.ceil(cy + half)) - max(0, math.floor(cy - half))

    region = landmark_crop(box, width, height)

    assert (region is None) == (clipped_width < 8 or clipped_height < 8)


# Mapping and sanity (LMK-02, LMK-04) ----------------------------------------------------------------


@given(st.lists(st.tuples(st.floats(-0.5, 1.5, width=32), st.floats(-0.5, 1.5, width=32)), min_size=1))
def test_normalised_points_map_onto_the_crop_in_frame_pixels(uv: list[tuple[float, float]]) -> None:
    normalised = np.array(uv, dtype=np.float32)

    points = to_frame(normalised, CROP)

    assert points.dtype == np.float32
    expected = np.column_stack([75 + normalised[:, 0] * 90, 85 + normalised[:, 1] * 90])
    np.testing.assert_allclose(points, expected, rtol=1e-6, atol=1e-4)


def test_the_crop_corners_map_to_the_crop_corners() -> None:
    corners = np.array([[0, 0], [1, 1]], dtype=np.float32)

    np.testing.assert_array_equal(to_frame(corners, CROP), [[75, 85], [165, 175]])


def test_the_centroid_must_lie_inside_the_face_box() -> None:
    assert centroid_inside(np.array([[100, 100], [140, 160]], dtype=np.float32), FACE_BOX)
    assert centroid_inside(np.array([[100, 100]], dtype=np.float32), FACE_BOX)  # edge counts
    assert not centroid_inside(np.array([[141, 130], [141, 131]], dtype=np.float32), FACE_BOX)


# CroppingFaceLandmarker over a scripted fitter (LMK-01..06) -----------------------------------------


def test_a_fit_comes_back_in_frame_pixels() -> None:
    landmarks = CroppingFaceLandmarker(ScriptedFitter(CENTRED)).landmarks(frame(), FACE)

    assert landmarks is not None
    np.testing.assert_allclose(landmarks.points, [[111, 121], [129, 139], [120, 130]], atol=1e-4)


def test_the_fitter_gets_the_rgb_crop_and_the_frame_is_left_alone() -> None:
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    image[85:175, 75:165] = (255, 0, 0)  # pure blue in BGR, exactly the crop
    image[85, 75] = (0, 0, 255)  # one red pixel at the crop's top-left
    before = image.copy()
    fitter = ScriptedFitter(CENTRED)

    CroppingFaceLandmarker(fitter).landmarks(Frame(0, 0.0, image), FACE)

    (crop,) = fitter.crops
    assert crop.shape == (90, 90, 3)
    np.testing.assert_array_equal(crop[1, 1], [0, 0, 255])  # blue, now in RGB order
    np.testing.assert_array_equal(crop[0, 0], [255, 0, 0])  # red, now in RGB order
    np.testing.assert_array_equal(image, before)


def test_no_fit_gives_none() -> None:
    assert CroppingFaceLandmarker(ScriptedFitter(None)).landmarks(frame(), FACE) is None


def test_a_fit_centred_off_the_face_gives_none() -> None:
    off_face = np.array([[0.9, 0.9], [0.95, 0.95]], dtype=np.float32)  # around (160, 170): outside the box

    assert CroppingFaceLandmarker(ScriptedFitter(off_face)).landmarks(frame(), FACE) is None


@pytest.mark.parametrize(
    ("width", "height", "fitted"),
    [(8, 8, True), (7, 8, False), (8, 7, False)],
)
def test_a_crop_is_fitted_from_eight_pixels_a_side(width: int, height: int, fitted: bool) -> None:  # noqa: FBT001
    fitter = ScriptedFitter(np.array([[0.5, 0.5]], dtype=np.float32))
    whole = Face(BoundingBox(0, 0, width, height), 0.9, np.zeros((5, 2), dtype=np.float32))

    result = CroppingFaceLandmarker(fitter).landmarks(frame(width, height), whole)

    assert (result is not None) is fitted
    assert len(fitter.crops) == int(fitted)


def test_a_tiny_crop_is_never_fitted() -> None:
    fitter = ScriptedFitter(CENTRED)
    tiny = Face(BoundingBox(1, 1, 4, 4), 0.9, np.zeros((5, 2), dtype=np.float32))

    assert CroppingFaceLandmarker(fitter).landmarks(frame(6, 6), tiny) is None
    assert fitter.crops == []


def test_closing_twice_closes_the_fitter_once() -> None:
    fitter = ScriptedFitter(None)
    landmarker = CroppingFaceLandmarker(fitter)

    landmarker.close()
    landmarker.close()

    assert fitter.closes == 1


# Model asset and lazy import (MDL-02, MDL-04) -------------------------------------------------------


def test_the_landmarker_asset_is_pinned_to_the_mediapipe_float16_v1_task() -> None:
    assert FACE_LANDMARKER.name == "face-landmarker"
    assert FACE_LANDMARKER.url == (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    )
    assert FACE_LANDMARKER.sha256 == "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
    assert FACE_LANDMARKER.filename == "face_landmarker.task"
    assert FACE_LANDMARKER.license == "Apache-2.0"


def test_importing_the_landmarker_module_does_not_import_mediapipe() -> None:
    code = "import sys, vultus.face.adapters.landmarks; print('mediapipe' in sys.modules)"

    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)  # noqa: S603

    assert result.stdout.strip() == "False"


# Real model (heavy) ---------------------------------------------------------------------------------


@pytest.mark.heavy
def test_real_landmarker_fits_one_face_per_still_crop() -> None:
    from mediapipe.tasks.python import vision  # noqa: PLC0415 - MediaPipe only in heavy tests

    from vultus.face.adapters.mediapipe_fitter import landmarker_options  # noqa: PLC0415

    options = landmarker_options(model_file(FACE_LANDMARKER))

    assert options.num_faces == 1
    assert options.running_mode is vision.RunningMode.IMAGE


@pytest.mark.heavy
def test_real_landmarker_finds_nothing_in_a_uniform_frame() -> None:
    landmarker = mediapipe_landmarker(model_file(FACE_LANDMARKER))
    face = Face(BoundingBox(560, 260, 720, 460), 0.95, np.zeros((5, 2), dtype=np.float32))

    try:
        assert landmarker.landmarks(uniform_frame(), face) is None
    finally:
        landmarker.close()


@pytest.mark.heavy
def test_real_landmarker_fits_478_points_centred_on_the_real_face() -> None:
    image = face_frame()
    (face, *_) = YuNetFaceDetector.from_model(model_file(YUNET)).detect(image)
    landmarker = mediapipe_landmarker(model_file(FACE_LANDMARKER))

    try:
        landmarks = landmarker.landmarks(image, face)
    finally:
        landmarker.close()

    assert landmarks is not None
    assert landmarks.points.shape == (478, 2)
    assert centroid_inside(landmarks.points, face.box)
