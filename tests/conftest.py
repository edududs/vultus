from pathlib import Path

import pytest

from tests.golden import write_golden_image, write_golden_video


@pytest.fixture(scope="session")
def golden_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """30 frames at 30 FPS, 160 x 120."""
    return write_golden_video(tmp_path_factory.mktemp("golden") / "golden.mp4")


@pytest.fixture(scope="session")
def golden_image(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_golden_image(tmp_path_factory.mktemp("golden") / "golden.png")
