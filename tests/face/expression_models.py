"""An expression model + card on disk for the fast gate: the shade-coded ONNX (`shade_model.py`)
with a card that matches it, optionally edited to break one promise."""

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from tests.fakes import SHADE_STEP
from tests.learning.shade_model import write_shade_model
from vultus.face.domain import Face
from vultus.learning.domain import (
    CLASS_COUNT,
    CardMetrics,
    ConfusionMatrix,
    ExpressionModelCard,
    FaceCropPolicy,
    ModelInterface,
    TrainingConfig,
    TrainingProvenance,
    TrainingSummary,
)
from vultus.shared.adapters.files import sha256_of
from vultus.shared.domain import BoundingBox, Expression, Frame

type CardEdit = Callable[[dict[str, object]], None]


def card_for(model: Path) -> ExpressionModelCard:
    return ExpressionModelCard(
        name=model.stem,
        model_file=model.name,
        model_sha256=sha256_of(model),
        interface=ModelInterface(),
        crop=FaceCropPolicy(),
        training=TrainingProvenance(
            dataset="shade-coded synthetic faces",
            config=TrainingConfig(epochs=1, seed=0),
            summary=TrainingSummary(best_epoch=1, best_val_accuracy=1.0, epochs=1, device="cpu"),
            versions=(("vultus", "0.1.0"),),
        ),
        test=CardMetrics(split="synthetic", confusion=ConfusionMatrix(np.eye(CLASS_COUNT, dtype=np.int64))),
    )


def write_expression_model(directory: Path, name: str = "ferplus-cnn", edit: CardEdit | None = None) -> Path:
    """`<directory>/<name>.onnx` (the shade model) and its card `<name>.json`; returns the model path."""
    directory.mkdir(parents=True, exist_ok=True)
    model = write_shade_model(directory / f"{name}.onnx")
    data = card_for(model).to_json_dict()
    if edit is not None:
        edit(data)
    (directory / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
    return model


def shade(expression: Expression) -> int:
    """The grey level the shade model reads as `expression`."""
    return SHADE_STEP * tuple(Expression).index(expression)


def face_at(x1: float, y1: float, x2: float, y2: float) -> Face:
    return Face(BoundingBox(x1, y1, x2, y2), 0.9, np.zeros((5, 2), dtype=np.float32))


def painted_frame(faces: list[tuple[Face, Expression]], width: int = 320, height: int = 240) -> Frame:
    """A black frame with each face's crop square (1.25 x its longer side, the default policy) and some margin
    painted in the shade of its expression."""
    image = np.zeros((height, width, 3), dtype=np.uint8)
    for face, expression in faces:
        crop = FaceCropPolicy().crop_box(face.box)
        x1, y1 = max(0, int(crop.x1) - 2), max(0, int(crop.y1) - 2)
        image[y1 : int(crop.y2) + 3, x1 : int(crop.x2) + 3] = shade(expression)
    return Frame(0, 0.0, image)
