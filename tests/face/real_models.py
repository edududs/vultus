"""Helpers for the heavy tests that need a real model file or a real face (TST-03)."""

import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from vultus.shared.adapters.model_files import require_model
from vultus.shared.domain import Frame, MissingModelError, ModelAsset

MODELS_DIR = Path(os.environ.get("VLTS_MODELS_DIR") or Path(__file__).resolve().parents[2] / "models")
"""`VLTS_MODELS_DIR` when set (as `vlts` reads it; a worktree has no `models/`), else the repo's."""
FACE_IMAGE = "VULTUS_FACE_IMAGE"
"""Path to a local image with one frontal face. Never committed: no images of real people in the repo."""


def model_file(asset: ModelAsset) -> Path:
    """The asset's verified file under the repo's `models/`; skips the test with the pull hint when it is
    missing (a corrupt file fails it)."""
    try:
        return require_model(asset, MODELS_DIR)
    except MissingModelError as missing:
        pytest.skip(str(missing))


def face_frame() -> Frame:
    """The frame of `VULTUS_FACE_IMAGE`; skips the test when the variable is unset."""
    value = os.environ.get(FACE_IMAGE)
    if not value:
        pytest.skip(f"set {FACE_IMAGE} to a local image with one frontal face")
    image = cv2.imdecode(np.fromfile(value, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        pytest.fail(f"{FACE_IMAGE}={value} is not a readable image")
    return Frame(0, 0.0, np.asarray(image, dtype=np.uint8))


def uniform_frame(width: int = 1280, height: int = 720) -> Frame:
    """A mid-grey frame: nothing in it looks like a face."""
    return Frame(0, 0.0, np.full((height, width, 3), 128, dtype=np.uint8))
