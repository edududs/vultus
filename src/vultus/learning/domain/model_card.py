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
from .calibration import Calibration
from .json_fields import JsonFields
from .metrics import ConfusionMatrix
from .training import TrainingConfig, TrainingSummary

CARD_SCHEMA = "vultus.expression-model-card/2"
"""Written from R4: `/1` plus `calibration` and `face_crop.alignment` (in place of `aligned`)."""
CARD_SCHEMA_V1 = "vultus.expression-model-card/1"
ALIGNMENTS = {False: "none", True: "eye-line"}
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
    times its longer side; pixels outside the frame are filled per `border`; when `aligned`, the square is
    turned about the box centre to level the eyes (CRP-02)."""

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
    calibration: Calibration | None = None
    """Applied to every prediction when present (CRD-02); `test` was measured with it."""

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
                "alignment": ALIGNMENTS[crop.aligned],
            },
            "calibration": None if self.calibration is None else self.calibration.to_json_dict(),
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
        """Reads a `/2` or `/1` card; refuses another schema, class order or tensor layout (EXP-04)."""
        schema = data.get("schema")
        _require(schema in {CARD_SCHEMA, CARD_SCHEMA_V1}, f"unknown card schema {schema!r}")
        _require(
            data.get("classes") == list(CLASS_NAMES),
            f"classes must be {list(CLASS_NAMES)} (AD-012), got {data.get('classes')!r}",
        )
        card = JsonFields(data, "card field")
        model, inputs, output = card.section("model"), card.section("input"), card.section("output")
        shape = inputs.items("shape")
        _require(len(shape) == 4, "card field input.shape must be [N, 1, side, side]")  # noqa: PLR2004 - NCHW
        side = _as_int(shape[2], "card field input.shape[2]")
        _require(
            shape == [None, 1, side, side] and inputs.text("layout") == "NCHW",
            "input must be NCHW [N, 1, side, side]",
        )
        _require(
            inputs.text("dtype") == "float32" and output.text("dtype") == "float32", "tensors must be float32"
        )
        _require(output.items("shape") == [None, CLASS_COUNT], f"output must be [N, {CLASS_COUNT}]")
        value_max = inputs.numbers("value_range", 2)[1]
        crop, training, test = card.section("face_crop"), card.section("training"), card.section("test")
        calibration = card.value("calibration") if schema == CARD_SCHEMA else None
        config, summary = training.section("config"), training
        return cls(
            name=card.text("name"),
            model_file=model.text("file"),
            model_sha256=model.text("sha256"),
            interface=ModelInterface(
                input_name=inputs.text("name"),
                output_name=output.text("name"),
                side=side,
                value_max=value_max,
                grey_conversion=inputs.text("grey_conversion"),
                resize=inputs.text("resize"),
            ),
            crop=FaceCropPolicy(
                scale=crop.number("scale"),
                border=crop.text("border"),
                aligned=_aligned(crop, schema == CARD_SCHEMA),
            ),
            training=TrainingProvenance(
                dataset=training.text("dataset"),
                config=TrainingConfig(
                    epochs=config.integer("epochs"),
                    batch_size=config.integer("batch_size"),
                    learning_rate=config.number("learning_rate"),
                    weight_decay=config.number("weight_decay"),
                    label_smoothing=config.number("label_smoothing"),
                    class_weight_power=config.number("class_weight_power"),
                    seed=config.integer("seed"),
                ),
                summary=TrainingSummary(
                    best_epoch=summary.integer("best_epoch"),
                    best_val_accuracy=summary.number("best_val_accuracy"),
                    epochs=summary.integer("epochs"),
                    device=summary.text("device"),
                ),
                versions=_versions(training.section("versions")),
            ),
            test=CardMetrics(split=test.text("split"), confusion=ConfusionMatrix(_matrix(test))),
            calibration=None
            if calibration is None
            else Calibration.from_json_dict(calibration, "card field calibration"),
        )


def _aligned(crop: JsonFields, v2: bool) -> bool:  # noqa: FBT001 - which schema's field
    if not v2:
        aligned = crop.value("aligned")
        _require(isinstance(aligned, bool), "card field face_crop.aligned must be a boolean")
        return cast("bool", aligned)
    alignment = crop.text("alignment")
    known = {name: aligned for aligned, name in ALIGNMENTS.items()}
    _require(
        alignment in known,
        f"card field face_crop.alignment must be one of {sorted(known)}, got {alignment!r}",
    )
    return known[alignment]


def _versions(versions: JsonFields) -> tuple[tuple[str, str], ...]:
    return tuple((key, versions.text(key)) for key in sorted(versions.keys()))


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


def _as_int(value: object, name: str) -> int:
    _require(isinstance(value, int) and not isinstance(value, bool), f"{name} must be an integer")
    return cast("int", value)


def _matrix(test: JsonFields) -> NDArray[np.int64]:
    rows = test.items("confusion")
    _require(len(rows) == CLASS_COUNT, f"card field test.confusion must have {CLASS_COUNT} rows")
    counts: list[list[int]] = []
    for row in rows:
        _require(isinstance(row, list), "card field test.confusion must hold lists")
        cells = cast("list[object]", row)
        _require(len(cells) == CLASS_COUNT, f"card field test.confusion rows must have {CLASS_COUNT} cells")
        counts.append([_as_int(cell, "card field test.confusion") for cell in cells])
    return np.array(counts, dtype=np.int64)
