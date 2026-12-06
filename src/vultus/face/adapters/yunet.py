"""Face detection with YuNet on OpenCV DNN (AD-006), the opencv_zoo model (MIT)."""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, Self

import cv2
import numpy as np
from numpy.typing import NDArray

from vultus.face.domain import DETECTION_MAX_SIDE, Face, detection_size
from vultus.shared.domain import BoundingBox, Frame, InvalidValueError, ModelAsset, as_array

YUNET = ModelAsset(
    name="yunet",
    url=(
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/f12e12798e8314f7c074a6656816c048dcc95b7a"
        "/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
    ),
    sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    filename="face_detection_yunet_2023mar.onnx",
    license="MIT",
)

SCORE_THRESHOLD = 0.9
NMS_THRESHOLD = 0.3
TOP_K = 5000
"""opencv_zoo's defaults for YuNet (FDT-01)."""

_ROW = 15  # x, y, w, h, 5 keypoints (x, y), score
_KEYPOINTS = slice(4, 14)


class YuNetNet(Protocol):
    """The part of `cv2.FaceDetectorYN` the detector uses."""

    def setInputSize(self, input_size: tuple[int, int], /) -> None: ...  # noqa: N802 - OpenCV's method name

    def detect(self, image: NDArray[np.uint8], /) -> tuple[int, object]: ...


def decode_rows(
    rows: NDArray[np.float32], x_factor: float, y_factor: float, width: int, height: int
) -> list[Face]:
    """YuNet's `N x 15` rows as faces in frame pixels (FDT-03/04).

    Coordinates are rescaled per axis, the box clipped to `width x height`, the score clamped to `[0, 1]`.
    A row with a non-finite value or an empty clipped box is skipped.
    """
    faces: list[Face] = []
    for row in rows:
        if not np.isfinite(row).all():
            continue
        x, y, w, h = (float(value) for value in row[:4])
        try:
            box = BoundingBox(x * x_factor, y * y_factor, (x + w) * x_factor, (y + h) * y_factor)
        except InvalidValueError:
            continue
        clipped = box.clip(width, height)
        if clipped is None:
            continue
        keypoints = (row[_KEYPOINTS].reshape(5, 2) * np.array([x_factor, y_factor])).astype(np.float32)
        faces.append(Face(clipped, min(1.0, max(0.0, float(row[-1]))), keypoints))
    return faces


class YuNetFaceDetector:
    """Every face in a frame, found on a copy scaled down to `max_side` (FDT-02) and mapped back."""

    def __init__(self, net: YuNetNet, *, max_side: int = DETECTION_MAX_SIDE) -> None:
        self._net = net
        self._max_side = max_side
        self._input_size: tuple[int, int] | None = None

    @classmethod
    def from_model(
        cls,
        path: Path,
        *,
        score_threshold: float = SCORE_THRESHOLD,
        nms_threshold: float = NMS_THRESHOLD,
        top_k: int = TOP_K,
    ) -> Self:
        """The detector on the model file at `path` (resolved and verified by the caller, MDL-03)."""
        return cls(yunet_net(path, score_threshold=score_threshold, nms_threshold=nms_threshold, top_k=top_k))

    def detect(self, frame: Frame) -> Sequence[Face]:
        size = detection_size(frame.width, frame.height, self._max_side)
        same_size = size == (frame.width, frame.height)
        image = frame.image if same_size else cv2.resize(frame.image, size, interpolation=cv2.INTER_AREA)
        if size != self._input_size:
            self._net.setInputSize(size)
            self._input_size = size
        _, raw = self._net.detect(np.asarray(image, dtype=np.uint8))
        return decode_rows(
            _rows(raw), frame.width / size[0], frame.height / size[1], frame.width, frame.height
        )


def yunet_net(
    path: Path,
    *,
    score_threshold: float = SCORE_THRESHOLD,
    nms_threshold: float = NMS_THRESHOLD,
    top_k: int = TOP_K,
) -> cv2.FaceDetectorYN:
    """OpenCV's YuNet on the model at `path`; the input size is set per frame size by the detector."""
    return cv2.FaceDetectorYN.create(str(path), "", (1, 1), score_threshold, nms_threshold, top_k)


def _rows(raw: object) -> NDArray[np.float32]:
    """YuNet's output as `N x 15` float32; `None` (no face) as `0 x 15`."""
    array = as_array(raw)
    if array is None:
        return np.empty((0, _ROW), dtype=np.float32)
    return array.astype(np.float32, copy=False).reshape(-1, _ROW)
