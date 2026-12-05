"""A tiny real ONNX model with the exported interface (EXP-01), built with `onnx.helper` — no torch.

It maps a grey face to the class whose shade (`SHADE_STEP * c`) is nearest the image's mean pixel, like
`tests.fakes.NearestShadeScorer`, so ONNX Runtime adapters can be tested on the fast gate.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from tests.fakes import SHADE_STEP
from vultus.learning.domain import CLASS_COUNT, MODEL_SIDE, ModelInterface


def write_shade_model(path: Path, interface: ModelInterface | None = None) -> Path:
    names = interface or ModelInterface()
    pixels = MODEL_SIDE * MODEL_SIDE
    initialisers = [
        numpy_helper.from_array(np.full((pixels, 1), 1 / pixels, dtype=np.float32), "mean_weights"),
        numpy_helper.from_array(SHADE_STEP * np.arange(CLASS_COUNT, dtype=np.float32), "shades"),
        numpy_helper.from_array(np.array([-1.0], dtype=np.float32), "minus_one"),
    ]
    nodes = [
        helper.make_node("Flatten", [names.input_name], ["flat"], axis=1),
        helper.make_node("MatMul", ["flat", "mean_weights"], ["mean"]),
        helper.make_node("Sub", ["mean", "shades"], ["offset"]),
        helper.make_node("Mul", ["offset", "offset"], ["square"]),
        helper.make_node("Mul", ["square", "minus_one"], ["logits"]),
        helper.make_node("Softmax", ["logits"], [names.output_name], axis=1),
    ]
    graph = helper.make_graph(
        nodes,
        "shade",
        [
            helper.make_tensor_value_info(
                names.input_name, TensorProto.FLOAT, ["N", 1, MODEL_SIDE, MODEL_SIDE]
            )
        ],
        [helper.make_tensor_value_info(names.output_name, TensorProto.FLOAT, ["N", CLASS_COUNT])],
        initialisers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 9
    onnx.checker.check_model(model)  # pyright: ignore[reportUnknownMemberType] - onnx types a path/IO parameter loosely
    onnx.save(model, str(path))  # pyright: ignore[reportUnknownMemberType] - onnx types a path/IO parameter loosely
    return path
