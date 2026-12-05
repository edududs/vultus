import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from vultus.shared.domain import Frame, InvalidFrameError

sides = st.integers(min_value=1, max_value=32)
images = st.tuples(sides, sides).flatmap(lambda hw: arrays(np.uint8, (hw[0], hw[1], 3)))
indices = st.integers(min_value=0, max_value=10**9)
timestamps = st.floats(min_value=0.0, max_value=1e9)


def image(height: int = 4, width: int = 6) -> np.ndarray[tuple[int, ...], np.dtype[np.uint8]]:
    return np.zeros((height, width, 3), dtype=np.uint8)


@given(indices, timestamps, images)
def test_accepts_a_valid_frame_and_reports_its_size(index: int, timestamp: float, pixels: np.ndarray) -> None:
    frame = Frame(index, timestamp, pixels)
    assert frame.width == pixels.shape[1]
    assert frame.height == pixels.shape[0]


@given(st.integers(max_value=-1))
def test_rejects_a_negative_index(index: int) -> None:
    with pytest.raises(InvalidFrameError):
        Frame(index, 0.0, image())


@pytest.mark.parametrize("timestamp", [-1e-9, -1.0, math.nan, math.inf, -math.inf])
def test_rejects_a_negative_or_non_finite_timestamp(timestamp: float) -> None:
    with pytest.raises(InvalidFrameError):
        Frame(0, timestamp, image())


@pytest.mark.parametrize(
    "pixels",
    [
        np.zeros((4, 6, 3), dtype=np.float32),  # wrong dtype
        np.zeros((4, 6, 3), dtype=np.uint16),  # wrong dtype
        np.zeros((4, 6), dtype=np.uint8),  # not three-dimensional
        np.zeros((1, 4, 6, 3), dtype=np.uint8),  # not three-dimensional
        np.zeros((4, 6, 1), dtype=np.uint8),  # not three channels
        np.zeros((4, 6, 4), dtype=np.uint8),  # not three channels
        np.zeros((0, 6, 3), dtype=np.uint8),  # no rows
        np.zeros((4, 0, 3), dtype=np.uint8),  # no columns
    ],
)
def test_rejects_an_image_that_is_not_uint8_height_by_width_by_three(pixels: np.ndarray) -> None:
    with pytest.raises(InvalidFrameError):
        Frame(0, 0.0, pixels)


def test_rejects_an_image_that_is_not_an_array() -> None:
    with pytest.raises(InvalidFrameError):
        Frame(0, 0.0, [[[0, 0, 0]]])  # pyright: ignore[reportArgumentType]


def test_accepts_a_non_contiguous_view_without_copying_it() -> None:
    view = image(4, 12)[:, ::2]
    assert not view.flags.c_contiguous

    frame = Frame(0, 0.0, view)

    assert frame.image is view
    assert (frame.width, frame.height) == (6, 4)
