"""CRP-02: the eye-line angle and the inverse map that levels it."""

import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from vultus.face.domain import PixelSquare, alignment_map, eye_angle
from vultus.shared.domain import InvalidValueError

KEYPOINTS = np.array([[40, 50], [60, 50], [50, 60], [42, 70], [58, 70]], dtype=np.float32)


def test_level_eyes_have_no_angle() -> None:
    assert eye_angle(KEYPOINTS) == 0.0


@pytest.mark.parametrize(("dy", "degrees"), [(20.0, 45.0), (-20.0, -45.0), (0.0, 0.0)])
def test_the_angle_is_positive_when_the_second_eye_is_lower(dy: float, degrees: float) -> None:
    keypoints = KEYPOINTS.copy()
    keypoints[1] = (60, 50 + dy)
    assert math.degrees(eye_angle(keypoints)) == pytest.approx(degrees)


@pytest.mark.parametrize(
    "keypoints",
    [
        np.zeros((1, 2), dtype=np.float32),
        np.zeros((5, 3), dtype=np.float32),
        np.zeros(10, dtype=np.float32),
        np.array([[0, 0], [np.nan, 1]], dtype=np.float32),
    ],
)
def test_keypoints_that_name_no_eye_line_are_refused(keypoints: np.ndarray) -> None:
    with pytest.raises(InvalidValueError):
        eye_angle(keypoints)


def test_no_angle_is_the_plain_crop_translation() -> None:
    np.testing.assert_array_equal(
        alignment_map(PixelSquare(-7, 12, 30), (8.0, 27.0), 0.0), [[1, 0, -7], [0, 1, 12]]
    )


@given(
    st.integers(-50, 50),
    st.integers(-50, 50),
    st.integers(1, 200),
    st.floats(-math.pi, math.pi),
    st.floats(-80, 80),
)
def test_the_eye_line_comes_out_level_through_the_centre(
    x: int, y: int, side: int, angle: float, d: float
) -> None:
    centre = (x + side / 2 + 0.3, y + side / 2 - 0.2)
    matrix = alignment_map(PixelSquare(x, y, side), centre, angle)
    # the crop pixel `d` right of the centre, on its level line, samples the image `d` along the tilted line
    crop_point = np.array([centre[0] - x + d, centre[1] - y, 1.0])
    expected = (centre[0] + d * math.cos(angle), centre[1] + d * math.sin(angle))
    assert tuple(matrix @ crop_point) == pytest.approx(expected, abs=1e-9)
