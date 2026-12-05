"""The window's first size: the frame scaled down to fit 1280 x 720, never up."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from vultus.output.domain import fit_within
from vultus.shared.domain import InvalidValueError

sizes = st.integers(min_value=1, max_value=8_000)


@given(sizes, sizes, sizes, sizes)
def test_result_fits_never_upscales_and_keeps_the_aspect_ratio(
    width: int, height: int, max_width: int, max_height: int
) -> None:
    fitted_width, fitted_height = fit_within(width, height, max_width, max_height)

    assert 1 <= fitted_width <= max(1, min(width, max_width))
    assert 1 <= fitted_height <= max(1, min(height, max_height))
    scale = min(1.0, max_width / width, max_height / height)
    assert abs(fitted_width - width * scale) <= 1
    assert abs(fitted_height - height * scale) <= 1


def test_full_hd_fits_into_720p() -> None:
    assert fit_within(1920, 1080, 1280, 720) == (1280, 720)


def test_small_frames_keep_their_size() -> None:
    assert fit_within(640, 480, 1280, 720) == (640, 480)


def test_ultrawide_is_bound_by_width() -> None:
    assert fit_within(3840, 1080, 1280, 720) == (1280, 360)


@pytest.mark.parametrize("sizes", [(0, 10, 10, 10), (10, 10, 10, -1)])
def test_empty_sizes_are_rejected(sizes: tuple[int, int, int, int]) -> None:
    with pytest.raises(InvalidValueError):
        fit_within(*sizes)
