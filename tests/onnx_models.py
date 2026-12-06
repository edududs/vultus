"""Synthetic ONNX graphs built in-repo with `onnx.helper` (AD-010): no weights are committed."""

import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from onnx import TensorProto, helper, numpy_helper

from vultus.shared.domain import ModelAsset

_OPSET = 17
_IR_VERSION = 9


def end2end_detector(
    side: int,
    dets: NDArray[np.float32],
    labels: NDArray[np.int64],
    *,
    input_shape: Sequence[int | str] | None = None,
) -> bytes:
    """Shaped like the mmdeploy YOLOX end2end export: input `input` 1x3xSxS float32 (or `input_shape`, names
    for dynamic axes), outputs `dets` 1xNx5 and `labels` 1xN that are the scripted rows whatever the image
    (boxes in input pixels)."""
    rows = dets.reshape(1, -1, 5).astype(np.float32)
    classes = labels.reshape(1, -1).astype(np.int64)
    graph = helper.make_graph(
        [
            helper.make_node("Constant", [], ["dets"], value=numpy_helper.from_array(rows)),
            helper.make_node("Constant", [], ["labels"], value=numpy_helper.from_array(classes)),
        ],
        "end2end",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, input_shape or [1, 3, side, side])],
        [
            helper.make_tensor_value_info("dets", TensorProto.FLOAT, [1, rows.shape[1], 5]),
            helper.make_tensor_value_info("labels", TensorProto.INT64, [1, classes.shape[1]]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", _OPSET)])
    model.ir_version = _IR_VERSION
    return model.SerializeToString()


def install(asset: ModelAsset, models_dir: Path, content: bytes) -> ModelAsset:
    """Write `content` where `asset` lives and return the asset re-pinned to its SHA-256."""
    path = asset.path_in(models_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return ModelAsset(
        asset.name,
        asset.url,
        hashlib.sha256(content).hexdigest(),
        asset.filename,
        asset.license,
        asset.archive_member,
    )
