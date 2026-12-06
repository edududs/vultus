"""DET-01: the square, aspect-keeping resize every frame gets before the detector."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from vultus.shared.domain import InvalidValueError
from vultus.tracking.domain import letterbox_for

sizes = st.integers(min_value=1, max_value=4096)
sides = st.integers(min_value=32, max_value=1024)


@given(sizes, sizes, sides)
def test_the_resized_frame_fills_one_side_and_fits_the_square(width: int, height: int, side: int) -> None:
    box = letterbox_for(width, height, side)

    assert (box.frame_width, box.frame_height, box.side) == (width, height, side)
    assert 1 <= box.width <= side
    assert 1 <= box.height <= side
    assert side in (box.width, box.height)


@given(sizes, sizes, sides)
def test_the_aspect_ratio_is_kept_within_rounding(width: int, height: int, side: int) -> None:
    box = letterbox_for(width, height, side)

    assert box.scale == min(side / width, side / height)
    assert abs(box.width - width * box.scale) <= 0.5 or box.width == 1
    assert abs(box.height - height * box.scale) <= 0.5 or box.height == 1


def test_a_720p_frame_into_416_is_scaled_by_0_325() -> None:
    box = letterbox_for(1280, 720, 416)

    assert (box.scale, box.width, box.height) == (0.325, 416, 234)


def test_a_frame_of_the_model_size_is_not_resized() -> None:
    box = letterbox_for(416, 416, 416)

    assert (box.scale, box.width, box.height) == (1.0, 416, 416)


def test_a_small_frame_is_scaled_up() -> None:
    assert letterbox_for(160, 120, 416).scale == 2.6


@pytest.mark.parametrize(("width", "height", "side"), [(0, 10, 416), (10, -1, 416), (10, 10, 0)])
def test_sizes_must_be_positive(width: int, height: int, side: int) -> None:
    with pytest.raises(InvalidValueError):
        letterbox_for(width, height, side)
