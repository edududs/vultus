"""Person detection with OpenMMLab's YOLOX end2end ONNX on ONNX Runtime (FR-04, AD-005, AD-006).

The exported graph already applies NMS, so the adapter only letterboxes the frame into the model's square
input, runs it and decodes the rows (pure steps in `tracking.domain`). Buffers are reused across frames of the
same size (NFR-03); the frame's own image is only read (AD-012).
"""

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from vultus.shared.adapters.onnx_runtime import CUDA_FIRST, OnnxSession, model_session
from vultus.shared.domain import CorruptModelError, Frame, ModelAsset, pull_hint
from vultus.tracking.domain import Detection, Letterbox, detections_from, letterbox_for

from .models import PERSON_DETECTOR

if TYPE_CHECKING:
    from numpy.typing import NDArray

DEFAULT_SCORE_THRESHOLD = 0.5
PAD_VALUE = 114
"""Grey of the letterbox padding, as in the model's training pipeline (`pipeline.json`)."""
_OUTPUTS = ["dets", "labels"]
_NCHW = 4


def _square_side(shape: Sequence[int | str | None]) -> int | None:
    """`S` when `shape` is the static `[1, 3, S, S]` the end2end export takes, else `None`."""
    if len(shape) != _NCHW:
        return None
    batch, channels, height, width = shape
    if (batch, channels) != (1, 3) or not isinstance(height, int) or height < 1 or height != width:
        return None
    return height


class YoloxPersonDetector:
    """`PersonDetector` over a session on the YOLOX end2end model at `model_path` (named in its errors)."""

    def __init__(
        self, session: OnnxSession, model_path: Path, *, score_threshold: float = DEFAULT_SCORE_THRESHOLD
    ) -> None:
        inputs = session.get_inputs()
        side = _square_side(inputs[0].shape) if len(inputs) == 1 else None
        if side is None:
            shapes = [list(model_input.shape) for model_input in inputs]
            msg = (
                f"model {PERSON_DETECTOR.name} at {model_path} takes {shapes}, expected one static "
                f"1x3xSxS input; {pull_hint(PERSON_DETECTOR.name)}"
            )
            raise CorruptModelError(msg)
        self._session = session
        self._input_name = inputs[0].name
        self._score_threshold = score_threshold
        self._side = side
        self._canvas = np.full((side, side, 3), PAD_VALUE, np.uint8)
        self._tensor = np.empty((1, 3, side, side), np.float32)
        self._letterbox: Letterbox | None = None
        self._resized = np.empty((0, 0, 3), np.uint8)

    @property
    def score_threshold(self) -> float:
        """The lowest score a detection is kept with."""
        return self._score_threshold

    def detect(self, frame: Frame) -> tuple[Detection, ...]:
        letterbox = letterbox_for(frame.width, frame.height, self._side)
        if letterbox != self._letterbox:
            self._letterbox = letterbox
            self._resized = np.empty((letterbox.height, letterbox.width, 3), np.uint8)
            self._canvas.fill(PAD_VALUE)
        cv2.resize(
            frame.image,
            (letterbox.width, letterbox.height),
            dst=self._resized,
            interpolation=cv2.INTER_LINEAR,
        )
        self._canvas[: letterbox.height, : letterbox.width] = self._resized
        np.copyto(self._tensor[0], self._canvas.transpose(2, 0, 1))
        dets, labels = self._session.run(_OUTPUTS, {self._input_name: self._tensor})
        rows: NDArray[np.float32] = np.asarray(dets, dtype=np.float32)[0]
        classes: NDArray[np.int64] = np.asarray(labels, dtype=np.int64)[0]
        return detections_from(rows, classes, letterbox, self._score_threshold)


def open_person_detector(
    models_dir: Path,
    providers: Sequence[str] = CUDA_FIRST,
    *,
    asset: ModelAsset = PERSON_DETECTOR,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
) -> YoloxPersonDetector:
    """The detector on the pulled, verified model, keeping detections from `score_threshold` up:
    `MissingModelError` / `CorruptModelError` otherwise."""
    return YoloxPersonDetector(
        model_session(asset, models_dir, providers),
        asset.path_in(models_dir),
        score_threshold=score_threshold,
    )
