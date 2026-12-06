"""YuNet face detection through its seam (FDT-01..06, MDL-01) and on the real model (heavy)."""

import math

import cv2
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from tests.face.real_models import face_frame, model_file, uniform_frame
from tests.fakes import ScriptedYuNetNet
from vultus.face.adapters.yunet import (
    NMS_THRESHOLD,
    SCORE_THRESHOLD,
    TOP_K,
    YUNET,
    YuNetFaceDetector,
    decode_rows,
    yunet_net,
)
from vultus.face.domain import DETECTION_MAX_SIDE, detection_size
from vultus.shared.domain import BoundingBox, Frame

KEYPOINTS_640 = [110, 70, 130, 70, 120, 80, 112, 95, 128, 95]
ROW_640 = [100, 50, 40, 60, *KEYPOINTS_640, 0.95]
"""One face in 640 x 360 detector pixels."""


def frame(width: int, height: int) -> Frame:
    return Frame(0, 0.0, np.zeros((height, width, 3), dtype=np.uint8))


def rows(*values: list[float]) -> np.ndarray:
    return np.array(values, dtype=np.float32)


# detection_size (FDT-02) ----------------------------------------------------------------------------


@given(st.integers(1, 4000), st.integers(1, 4000))
def test_detection_size_follows_the_spec_formula(width: int, height: int) -> None:
    longer = max(width, height)
    if longer <= DETECTION_MAX_SIDE:
        expected = (width, height)
    else:
        scale = DETECTION_MAX_SIDE / longer
        expected = (max(1, round(width * scale)), max(1, round(height * scale)))

    assert detection_size(width, height, DETECTION_MAX_SIDE) == expected


@given(st.integers(641, 4000), st.integers(1, 4000))
def test_a_large_frame_shrinks_to_the_max_side_keeping_its_aspect(width: int, height: int) -> None:
    size = detection_size(width, height, DETECTION_MAX_SIDE)

    assert max(size) == DETECTION_MAX_SIDE
    scale = DETECTION_MAX_SIDE / max(width, height)
    for side, exact in zip(size, (width * scale, height * scale), strict=True):
        assert side == 1 if exact < 0.5 else abs(side - exact) <= 0.5


def test_the_max_side_is_640() -> None:
    assert DETECTION_MAX_SIDE == 640
    assert detection_size(1280, 720, DETECTION_MAX_SIDE) == (640, 360)


# decode_rows (FDT-03, FDT-04) -----------------------------------------------------------------------


def test_a_row_is_rescaled_to_frame_pixels_with_keypoints_in_yunet_order() -> None:
    (face,) = decode_rows(rows(ROW_640), 2.0, 2.0, 1280, 720)

    assert face.box == BoundingBox(200, 100, 280, 220)
    assert face.score == pytest.approx(0.95)
    expected = np.array(KEYPOINTS_640, dtype=np.float32).reshape(5, 2) * 2
    np.testing.assert_array_equal(face.keypoints, expected)
    assert face.keypoints.dtype == np.float32


def test_x_and_y_are_rescaled_by_their_own_factor() -> None:
    (face,) = decode_rows(rows(ROW_640), 2.0, 3.0, 1280, 1080)

    assert face.box == BoundingBox(200, 150, 280, 330)
    np.testing.assert_array_equal(face.keypoints[0], [220, 210])


def test_a_box_past_the_frame_is_clipped_and_its_keypoints_kept() -> None:
    row = [-20, 300, 100, 100, -10, 320, 30, 320, 10, 340, -5, 360, 25, 360, 0.99]

    (face,) = decode_rows(rows(row), 1.0, 1.0, 640, 360)

    assert face.box == BoundingBox(0, 300, 80, 360)
    np.testing.assert_array_equal(face.keypoints[0], [-10, 320])


@pytest.mark.parametrize(("raw", "clamped"), [(1.2, 1.0), (-0.1, 0.0), (0.5, 0.5)])
def test_the_score_is_clamped_to_the_unit_interval(raw: float, clamped: float) -> None:
    (face,) = decode_rows(rows([*ROW_640[:14], raw]), 1.0, 1.0, 640, 360)

    assert face.score == pytest.approx(clamped)


@pytest.mark.parametrize(
    "bad",
    [
        [math.nan, *ROW_640[1:]],  # non-finite box
        [*ROW_640[:5], math.inf, *ROW_640[6:]],  # non-finite keypoint
        [*ROW_640[:14], math.nan],  # non-finite score
        [700, 50, 40, 60, *KEYPOINTS_640, 0.95],  # entirely right of the frame
        [100, 50, 0, 60, *KEYPOINTS_640, 0.95],  # zero width
    ],
)
def test_a_bad_row_is_skipped_and_the_others_kept(bad: list[float]) -> None:
    faces = decode_rows(rows(bad, ROW_640), 1.0, 1.0, 640, 360)

    assert [face.box for face in faces] == [BoundingBox(100, 50, 140, 110)]


# YuNetFaceDetector over a scripted net (FDT-02, FDT-05, FDT-06) -------------------------------------


def test_a_720p_frame_is_detected_at_640_by_360_and_mapped_back() -> None:
    net = ScriptedYuNetNet(rows(ROW_640))

    (face,) = YuNetFaceDetector(net).detect(frame(1280, 720))

    assert net.shapes == [(360, 640, 3)]
    assert face.box == BoundingBox(200, 100, 280, 220)
    np.testing.assert_array_equal(face.keypoints[2], [240, 160])


def test_the_detector_sees_the_frame_shrunk_with_inter_area() -> None:
    image = np.random.default_rng(3).integers(
        0, 256, (333, 1000, 3), dtype=np.uint8
    )  # an uneven 1.5625x shrink
    area = cv2.resize(image, (640, 213), interpolation=cv2.INTER_AREA)
    linear = cv2.resize(image, (640, 213), interpolation=cv2.INTER_LINEAR)
    assert not np.array_equal(area, linear)  # the input tells the two interpolations apart
    net = ScriptedYuNetNet(None)

    YuNetFaceDetector(net).detect(Frame(0, 0.0, image))

    np.testing.assert_array_equal(net.images[0], area)


def test_a_frame_whose_axes_shrink_unevenly_maps_each_axis_by_its_own_factor() -> None:
    net = ScriptedYuNetNet(rows(ROW_640))

    (face,) = YuNetFaceDetector(net).detect(frame(1000, 333))  # detected at 640 x 213

    assert net.shapes == [(213, 640, 3)]
    x_factor, y_factor = 1000 / 640, 333 / 213
    assert (face.box.x1, face.box.x2) == pytest.approx((100 * x_factor, 140 * x_factor))
    assert (face.box.y1, face.box.y2) == pytest.approx((50 * y_factor, 110 * y_factor))
    np.testing.assert_allclose(face.keypoints[0], [110 * x_factor, 70 * y_factor], rtol=1e-6)


def test_a_small_frame_is_detected_as_is() -> None:
    net = ScriptedYuNetNet(rows(ROW_640))

    (face,) = YuNetFaceDetector(net).detect(frame(320, 240))

    assert net.shapes == [(240, 320, 3)]
    assert face.box == BoundingBox(100, 50, 140, 110)


def test_the_frame_image_is_not_modified() -> None:
    image = np.random.default_rng(1).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    before = image.copy()

    YuNetFaceDetector(ScriptedYuNetNet(rows(ROW_640))).detect(Frame(0, 0.0, image))

    np.testing.assert_array_equal(image, before)


def test_no_detection_means_no_face() -> None:
    assert list(YuNetFaceDetector(ScriptedYuNetNet(None)).detect(frame(640, 360))) == []


def test_the_input_size_is_set_per_size_change_not_per_frame() -> None:
    net = ScriptedYuNetNet(None)
    detector = YuNetFaceDetector(net)

    for width, height in [(1280, 720), (1280, 720), (320, 240), (320, 240), (1280, 720)]:
        detector.detect(frame(width, height))

    assert net.input_sizes == [(640, 360), (320, 240), (640, 360)]


def test_the_thresholds_are_the_opencv_zoo_defaults() -> None:
    assert (SCORE_THRESHOLD, NMS_THRESHOLD, TOP_K) == (0.9, 0.3, 5000)


# Model asset (MDL-01) -------------------------------------------------------------------------------


def test_the_yunet_asset_is_pinned_to_the_opencv_zoo_file() -> None:
    assert YUNET.name == "yunet"
    assert YUNET.url == (
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/f12e12798e8314f7c074a6656816c048dcc95b7a"
        "/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
    )
    assert YUNET.sha256 == "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
    assert YUNET.filename == "face_detection_yunet_2023mar.onnx"
    assert YUNET.license == "MIT"


# Real model (heavy) ---------------------------------------------------------------------------------


@pytest.mark.heavy
def test_real_yunet_is_built_with_score_0_9_nms_0_3_and_top_k_5000() -> None:
    net = yunet_net(model_file(YUNET))

    assert net.getScoreThreshold() == pytest.approx(0.9)
    assert net.getNMSThreshold() == pytest.approx(0.3)
    assert net.getTopK() == 5000


@pytest.mark.heavy
def test_real_yunet_finds_no_face_in_a_uniform_frame() -> None:
    detector = YuNetFaceDetector.from_model(model_file(YUNET))

    assert list(detector.detect(uniform_frame())) == []


@pytest.mark.heavy
def test_real_yunet_finds_the_face_with_a_score_of_at_least_0_9() -> None:
    detector = YuNetFaceDetector.from_model(model_file(YUNET))
    image = face_frame()

    faces = detector.detect(image)

    assert faces
    assert all(face.score >= 0.9 for face in faces)
    assert all(face.box.x2 <= image.width and face.box.y2 <= image.height for face in faces)
