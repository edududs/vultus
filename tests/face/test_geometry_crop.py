"""XPR-02: the whole-pixel square of a face crop and its replicated border."""

import math

import cv2
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from vultus.face.domain import PixelSquare, pixel_square, replicate_crop
from vultus.shared.domain import BoundingBox, InvalidValueError

images = st.tuples(st.integers(1, 12), st.integers(1, 12)).flatmap(
    lambda size: arrays(np.uint8, (*size, 3), elements=st.integers(0, 255))
)
squares = st.builds(PixelSquare, st.integers(-30, 30), st.integers(-30, 30), st.integers(1, 25))


@given(images, squares)
def test_a_crop_is_the_square_with_the_nearest_edge_pixel_repeated_outside_the_image(
    image: np.ndarray, square: PixelSquare
) -> None:
    """Equal to OpenCV's `BORDER_REPLICATE`, even for a square wholly outside the image."""
    pad = 60
    bordered = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    expected = bordered[
        pad + square.y : pad + square.y + square.side, pad + square.x : pad + square.x + square.side
    ]

    crop = replicate_crop(image, square)

    assert crop.shape == (square.side, square.side, 3)
    np.testing.assert_array_equal(crop, expected)


def test_a_square_inside_the_image_is_cut_unchanged() -> None:
    image = np.arange(10 * 10 * 3, dtype=np.uint8).reshape(10, 10, 3)

    np.testing.assert_array_equal(replicate_crop(image, PixelSquare(2, 3, 4)), image[3:7, 2:6])


@given(
    st.floats(-500, 500),
    st.floats(-500, 500),
    st.floats(0.5, 300),
)
def test_a_pixel_square_has_the_rounded_side_and_stays_centred(cx: float, cy: float, side: float) -> None:
    square = pixel_square(BoundingBox(cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2))

    assert square.side == max(1, math.floor(side + 0.5 + 1e-6))
    assert abs(square.x + square.side / 2 - cx) <= 0.5 + 1e-6  # half a pixel, plus the tie tolerance
    assert abs(square.y + square.side / 2 - cy) <= 0.5 + 1e-6


quarters = st.integers(-2000, 2000).map(lambda q: q / 4)  # exact in binary: no float error in the shift


@given(
    quarters,
    quarters,
    st.integers(2, 1200).map(lambda q: q / 4),
    st.integers(-400, 400),
    st.integers(-400, 400),
)
def test_a_whole_pixel_shift_of_the_box_shifts_its_square_alike(
    x: float, y: float, side: float, dx: int, dy: int
) -> None:
    """CRP-03: a crop re-cut from a stored crop (the frame shifted by its origin) covers the same pixels."""
    square = pixel_square(BoundingBox(x, y, x + side, y + side))
    shifted = pixel_square(BoundingBox(x + dx, y + dy, x + side + dx, y + side + dy))
    assert shifted == PixelSquare(square.x + dx, square.y + dy, square.side)


def test_halves_round_up_wherever_the_box_is() -> None:
    """The second box is the first moved by (50, 45); rounding halves to even would put the first square at
    y -8 and the second at 38 - 45 = -7, a pixel apart."""
    assert pixel_square(BoundingBox(-12.5, -7.5, 62.5, 67.5)) == PixelSquare(-12, -7, 75)
    assert pixel_square(BoundingBox(37.5, 37.5, 112.5, 112.5)) == PixelSquare(38, 38, 75)


def test_a_pixel_square_takes_the_longer_side_of_its_box() -> None:
    assert pixel_square(BoundingBox(10, 10, 30, 50)) == PixelSquare(0, 10, 40)


def test_a_box_under_a_pixel_still_gives_a_one_pixel_square() -> None:
    assert pixel_square(BoundingBox(4.0, 4.0, 4.2, 4.2)) == PixelSquare(4, 4, 1)


def test_a_square_needs_a_side_of_at_least_one_pixel() -> None:
    with pytest.raises(InvalidValueError):
        PixelSquare(0, 0, 0)
