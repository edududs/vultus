"""CAP-04: a still image is frame 0 at 0.0, then the source is exhausted; gray and alpha become BGR."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from tests.golden import golden_frame, write_golden_image
from vultus.capture.adapters.image import ImageFileSource
from vultus.capture.domain import SourceUnavailableError


def test_serves_the_image_once_as_frame_zero(golden_image: Path) -> None:
    source = ImageFileSource(golden_image)

    frame = source.read()

    assert frame is not None
    assert (frame.index, frame.timestamp) == (0, 0.0)
    np.testing.assert_array_equal(frame.image, golden_frame(0))
    assert [source.read(), source.read()] == [None, None]


def test_gray_image_becomes_three_equal_channels(tmp_path: Path) -> None:
    gray = cv2.cvtColor(golden_frame(0), cv2.COLOR_BGR2GRAY)
    path = write_golden_image(tmp_path / "gray.png", gray)

    frame = ImageFileSource(path).read()

    assert frame is not None
    assert frame.image.shape == (*gray.shape, 3)
    for channel in range(3):
        np.testing.assert_array_equal(frame.image[..., channel], gray)


def test_alpha_channel_is_dropped(tmp_path: Path) -> None:
    bgra = cv2.cvtColor(golden_frame(0), cv2.COLOR_BGR2BGRA)
    path = write_golden_image(tmp_path / "alpha.png", bgra)

    frame = ImageFileSource(path).read()

    assert frame is not None
    np.testing.assert_array_equal(frame.image, golden_frame(0))


def test_path_with_non_ascii_characters_opens(tmp_path: Path) -> None:
    path = write_golden_image(tmp_path / "expressão.png")

    assert ImageFileSource(path).read() is not None


@pytest.mark.parametrize("content", [None, b"", b"not an image" * 10], ids=["missing", "empty", "garbage"])
def test_unreadable_image_is_unavailable_and_names_the_path(tmp_path: Path, content: bytes | None) -> None:
    path = tmp_path / "broken.png"
    if content is not None:
        path.write_bytes(content)

    with pytest.raises(SourceUnavailableError, match=r"broken\.png"):
        ImageFileSource(path)
