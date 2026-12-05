from pathlib import Path

import pytest
from hypothesis import settings

from tests.golden import write_golden_image, write_golden_video

# Per-example deadlines flake when the machine is busy (e.g. a GPU training run in a parallel lane);
# hung tests are caught by pytest-timeout instead.
settings.register_profile("vultus", deadline=None)
settings.load_profile("vultus")


@pytest.fixture(scope="session")
def golden_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """30 frames at 30 FPS, 160 x 120."""
    return write_golden_video(tmp_path_factory.mktemp("golden") / "golden.mp4")


@pytest.fixture(scope="session")
def golden_image(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_golden_image(tmp_path_factory.mktemp("golden") / "golden.png")
