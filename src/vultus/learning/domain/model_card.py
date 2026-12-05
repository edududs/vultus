"""The expression model card: the preprocessing contract every consumer of an exported model obeys (M6).

It travels as JSON next to `<name>.onnx`. Only the values that can vary are fields; the rest (layout, dtype,
channel count, class order) are fixed by the schema version and checked when a card is read (EXP-04).
"""

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray

from vultus.shared.domain import BoundingBox, Expression, InvalidValueError

from .arrays import CLASS_COUNT, MODEL_SIDE
from .metrics import ConfusionMatrix
from .training import TrainingConfig, TrainingSummary

CARD_SCHEMA = "vultus.expression-model-card/1"
CLASS_NAMES = tuple(expression.value for expression in Expression)
_SHA256 = re.compile(r"[0-9a-f]{64}")

type Json = dict[str, object]


def _require(condition: bool, message: str) -> None:  # noqa: FBT001 - a predicate, not a flag
    if not condition:
        raise InvalidValueError(message)


@dataclass(frozen=True, slots=True)
class ModelInterface:
    """The tensors of the exported graph. Input `float32 [N, 1, side, side]` grey pixels in
    `[0, value_max]`; output `float32 [N, 7]` probabilities in `tuple(Expression)` order. Normalisation and
    softmax happen inside the graph."""

    input_name: str = "faces"
    output_name: str = "scores"
    side: int = MODEL_SIDE
    value_max: float = 255.0
    grey_conversion: str = "BT.601 luma from BGR (cv2.COLOR_BGR2GRAY)"
    resize: str = "cv2.INTER_AREA"

    def __post_init__(self) -> None:
        _require(bool(self.input_name) and bool(self.output_name), "tensor names must not be empty")
        _require(self.side >= 1, f"side must be >= 1, got {self.side}")
        _require(math.isfinite(self.value_max) and self.value_max > 0, "value_max must be finite and > 0")
        _require(bool(self.grey_conversion) and bool(self.resize), "conversions must be named")


@dataclass(frozen=True, slots=True)
class FaceCropPolicy:
    """How to cut a face out of a frame before resizing it: a square centred on the face box, `scale`
    times its longer side; pixels outside the frame are filled per `border`; no landmark alignment."""

    scale: float = 1.25
    border: str = "replicate"
    aligned: bool = False

    def __post_init__(self) -> None:
        _require(
            math.isfinite(self.scale) and self.scale > 0, f"scale must be finite and > 0, got {self.scale}"
        )
        _require(bool(self.border), "border must be named")

    def crop_box(self, box: BoundingBox) -> BoundingBox:
        """The square region to crop for `box`; it may extend past the frame."""
        cx, cy = box.center
        half = self.scale * max(box.width, box.height) / 2
        return BoundingBox(cx - half, cy - half, cx + half, cy + half)


@dataclass(frozen=True, slots=True)
class TrainingProvenance:
    """Where the weights came from: data, recipe, outcome and library versions."""

    dataset: str
    config: TrainingConfig
    summary: TrainingSummary
    versions: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        _require(bool(self.dataset), "dataset must be named")


@dataclass(frozen=True, slots=True)
class CardMetrics:
    """Evaluation of the exported model on one split."""

    split: str
    confusion: ConfusionMatrix

    def __post_init__(self) -> None:
        _require(bool(self.split), "split must be named")


@dataclass(frozen=True, slots=True)
class ExpressionModelCard:
    name: str
    model_file: str
    model_sha256: str
    interface: ModelInterface
    crop: FaceCropPolicy
    training: TrainingProvenance
    test: CardMetrics

    def __post_init__(self) -> None:
        _require(bool(self.name), "name must not be empty")
        _require(bool(self.model_file), "model_file must not be empty")
        _require(
            _SHA256.fullmatch(self.model_sha256) is not None,
            f"model_sha256 must be 64 lowercase hex digits, got {self.model_sha256!r}",
        )

    def to_json_dict(self) -> Json:
        interface, crop, training, test = self.interface, self.crop, self.training, self.test
        matrix = test.confusion
        precision, recall, f1, support = matrix.precision, matrix.recall, matrix.f1, matrix.support
        return {
            "schema": CARD_SCHEMA,
            "name": self.name,
            "model": {"file": self.model_file, "sha256": self.model_sha256},
            "input": {
                "name": interface.input_name,
                "layout": "NCHW",
                "shape": [None, 1, interface.side, interface.side],
                "dtype": "float32",
                "colour": "grey",
                "value_range": [0.0, interface.value_max],
                "normalisation": "inside the model",
                "grey_conversion": interface.grey_conversion,
                "resize": interface.resize,
            },
            "output": {
                "name": interface.output_name,
                "shape": [None, CLASS_COUNT],
                "dtype": "float32",
                "kind": "probabilities (softmax inside the model)",
            },
            "classes": list(CLASS_NAMES),
            "face_crop": {
                "square": True,
                "centre": "face box centre",
                "scale": crop.scale,
                "border": crop.border,
                "aligned": crop.aligned,
            },
            "training": {
                "dataset": training.dataset,
                "config": _config_dict(training.config),
                "epochs": training.summary.epochs,
                "best_epoch": training.summary.best_epoch,
                "best_val_accuracy": training.summary.best_val_accuracy,
                "device": training.summary.device,
                "versions": dict(training.versions),
            },
            "test": {
                "split": test.split,
                "samples": matrix.total,
                "accuracy": matrix.accuracy,
                "balanced_accuracy": matrix.balanced_accuracy,
                "macro_f1": matrix.macro_f1,
                "per_class": {
                    name: {
                        "precision": float(precision[i]),
                        "recall": float(recall[i]),
                        "f1": float(f1[i]),
                        "support": int(support[i]),
                    }
                    for i, name in enumerate(CLASS_NAMES)
                },
                "confusion": matrix.counts.tolist(),
            },
        }

    @classmethod
    def from_json_dict(cls, data: Mapping[str, object]) -> "ExpressionModelCard":
        """Read a card; a different schema, class order or fixed tensor layout is refused (EXP-04)."""
        _require(data.get("schema") == CARD_SCHEMA, f"unknown card schema {data.get('schema')!r}")
        _require(
            data.get("classes") == list(CLASS_NAMES),
            f"classes must be {list(CLASS_NAMES)} (AD-012), got {data.get('classes')!r}",
        )
        model, inputs, output = _section(data, "model"), _section(data, "input"), _section(data, "output")
        side = _int(inputs, "input", "shape", index=2)
        _require(
            inputs.get("shape") == [None, 1, side, side] and inputs.get("layout") == "NCHW",
            "input must be NCHW [N, 1, side, side]",
        )
        _require(
            inputs.get("dtype") == "float32" and output.get("dtype") == "float32", "tensors must be float32"
        )
        _require(output.get("shape") == [None, CLASS_COUNT], f"output must be [N, {CLASS_COUNT}]")
        value_range = _list(inputs, "input", "value_range")
        crop, training, test = _section(data, "face_crop"), _section(data, "training"), _section(data, "test")
        config = _section(training, "config")
        return cls(
            name=_str(data, "card", "name"),
            model_file=_str(model, "model", "file"),
            model_sha256=_str(model, "model", "sha256"),
            interface=ModelInterface(
                input_name=_str(inputs, "input", "name"),
                output_name=_str(output, "output", "name"),
                side=side,
                value_max=_number(value_range, "input", "value_range", 1),
                grey_conversion=_str(inputs, "input", "grey_conversion"),
                resize=_str(inputs, "input", "resize"),
            ),
            crop=FaceCropPolicy(
                scale=_float(crop, "face_crop", "scale"),
                border=_str(crop, "face_crop", "border"),
                aligned=_bool(crop, "face_crop", "aligned"),
            ),
            training=TrainingProvenance(
                dataset=_str(training, "training", "dataset"),
                config=TrainingConfig(
                    epochs=_int(config, "config", "epochs"),
                    batch_size=_int(config, "config", "batch_size"),
                    learning_rate=_float(config, "config", "learning_rate"),
                    weight_decay=_float(config, "config", "weight_decay"),
                    label_smoothing=_float(config, "config", "label_smoothing"),
                    class_weight_power=_float(config, "config", "class_weight_power"),
                    seed=_int(config, "config", "seed"),
                ),
                summary=TrainingSummary(
                    best_epoch=_int(training, "training", "best_epoch"),
                    best_val_accuracy=_float(training, "training", "best_val_accuracy"),
                    epochs=_int(training, "training", "epochs"),
                    device=_str(training, "training", "device"),
                ),
                versions=_versions(_section(training, "versions")),
            ),
            test=CardMetrics(
                split=_str(test, "test", "split"),
                confusion=ConfusionMatrix(_matrix(test)),
            ),
        )


def _versions(versions: Mapping[str, object]) -> tuple[tuple[str, str], ...]:
    return tuple((key, _str(versions, "versions", key)) for key in sorted(versions))


def _config_dict(config: TrainingConfig) -> Json:
    return {
        "epochs": config.epochs,
        "batch_size": config.batch_size,
        "learning_rate": config.learning_rate,
        "weight_decay": config.weight_decay,
        "label_smoothing": config.label_smoothing,
        "class_weight_power": config.class_weight_power,
        "seed": config.seed,
    }


# --- Reading untyped JSON: each helper names the field it refuses ------------------------------------


def _field(data: Mapping[str, object], where: str, key: str) -> object:
    _require(key in data, f"card field {where}.{key} is missing")
    return data[key]


def _section(data: Mapping[str, object], key: str) -> Mapping[str, object]:
    value = _field(data, "card", key)
    _require(isinstance(value, dict), f"card field {key} must be an object")
    return cast("Mapping[str, object]", value)


def _list(data: Mapping[str, object], where: str, key: str) -> list[object]:
    value = _field(data, where, key)
    _require(isinstance(value, list), f"card field {where}.{key} must be a list")
    return cast("list[object]", value)


def _str(data: Mapping[str, object], where: str, key: str) -> str:
    value = _field(data, where, key)
    _require(isinstance(value, str), f"card field {where}.{key} must be a string")
    return cast("str", value)


def _bool(data: Mapping[str, object], where: str, key: str) -> bool:
    value = _field(data, where, key)
    _require(isinstance(value, bool), f"card field {where}.{key} must be a boolean")
    return cast("bool", value)


def _as_int(value: object, name: str) -> int:
    _require(isinstance(value, int) and not isinstance(value, bool), f"card field {name} must be an integer")
    return cast("int", value)


def _int(data: Mapping[str, object], where: str, key: str, index: int | None = None) -> int:
    if index is None:
        return _as_int(_field(data, where, key), f"{where}.{key}")
    values = _list(data, where, key)
    _require(len(values) > index, f"card field {where}.{key} is too short")
    return _as_int(values[index], f"{where}.{key}[{index}]")


def _number(values: list[object], where: str, key: str, index: int) -> float:
    _require(len(values) > index, f"card field {where}.{key} is too short")
    value = values[index]
    _require(
        isinstance(value, int | float) and not isinstance(value, bool),
        f"card field {where}.{key}[{index}] must be a number",
    )
    return float(cast("float", value))


def _float(data: Mapping[str, object], where: str, key: str) -> float:
    return _number([_field(data, where, key)], where, key, 0)


def _matrix(test: Mapping[str, object]) -> NDArray[np.int64]:
    rows = _list(test, "test", "confusion")
    _require(len(rows) == CLASS_COUNT, f"card field test.confusion must have {CLASS_COUNT} rows")
    counts: list[list[int]] = []
    for row in rows:
        _require(isinstance(row, list), "card field test.confusion must hold lists")
        cells = cast("list[object]", row)
        _require(len(cells) == CLASS_COUNT, f"card field test.confusion rows must have {CLASS_COUNT} cells")
        counts.append([_as_int(cell, "test.confusion") for cell in cells])
    return np.array(counts, dtype=np.int64)
