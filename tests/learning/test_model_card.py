"""EXP-03, EXP-04, CRD-01: the model card and the face-crop policy it carries."""

import copy
import dataclasses
import json
from typing import cast

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from vultus.learning.domain import (
    CARD_SCHEMA,
    CARD_SCHEMA_V1,
    CLASS_COUNT,
    Calibration,
    CardMetrics,
    ConfusionMatrix,
    ExpressionModelCard,
    FaceCropPolicy,
    ModelInterface,
    TrainingConfig,
    TrainingProvenance,
    TrainingSummary,
)
from vultus.shared.domain import BoundingBox, Expression, InvalidValueError

SHA = "ab" * 32


def make_card() -> ExpressionModelCard:
    counts = np.arange(CLASS_COUNT * CLASS_COUNT, dtype=np.int64).reshape(CLASS_COUNT, CLASS_COUNT)
    return ExpressionModelCard(
        name="ferplus-cnn",
        model_file="ferplus-cnn.onnx",
        model_sha256=SHA,
        interface=ModelInterface(),
        crop=FaceCropPolicy(),
        training=TrainingProvenance(
            dataset="FER2013 images + FER+ majority labels",
            config=TrainingConfig(epochs=5, seed=7),
            summary=TrainingSummary(best_epoch=4, best_val_accuracy=0.81, epochs=5, device="cuda"),
            versions=(("torch", "2.14.1+cu130"), ("vultus", "0.1.0")),
        ),
        test=CardMetrics(split="ferplus/test", confusion=ConfusionMatrix(counts)),
    )


def as_json(card: ExpressionModelCard) -> dict[str, object]:
    loaded: dict[str, object] = json.loads(json.dumps(card.to_json_dict()))
    return loaded


def test_card_states_the_contract_m6_obeys() -> None:
    data = as_json(make_card())
    assert data["schema"] == CARD_SCHEMA
    assert data["classes"] == [e.value for e in Expression]  # AD-012
    assert data["model"] == {"file": "ferplus-cnn.onnx", "sha256": SHA}
    assert data["input"] == {
        "name": "faces",
        "layout": "NCHW",
        "shape": [None, 1, 48, 48],
        "dtype": "float32",
        "colour": "grey",
        "value_range": [0.0, 255.0],
        "normalisation": "inside the model",
        "grey_conversion": "BT.601 luma from BGR (cv2.COLOR_BGR2GRAY)",
        "resize": "cv2.INTER_AREA",
    }
    assert data["output"] == {
        "name": "scores",
        "shape": [None, 7],
        "dtype": "float32",
        "kind": "probabilities (softmax inside the model)",
    }
    assert data["face_crop"] == {
        "square": True,
        "centre": "face box centre",
        "scale": 1.25,
        "border": "replicate",
        "alignment": "none",
    }
    assert data["calibration"] is None


def test_card_records_provenance_and_test_metrics() -> None:
    card = make_card()
    data = as_json(card)
    training = data["training"]
    assert isinstance(training, dict)
    assert training["dataset"] == "FER2013 images + FER+ majority labels"
    assert training["config"]["seed"] == 7
    assert training["config"]["epochs"] == 5
    assert (training["best_epoch"], training["best_val_accuracy"], training["device"]) == (4, 0.81, "cuda")
    assert training["versions"] == {"torch": "2.14.1+cu130", "vultus": "0.1.0"}
    test = data["test"]
    assert isinstance(test, dict)
    matrix = card.test.confusion
    assert test["split"] == "ferplus/test"
    assert test["samples"] == matrix.total
    assert test["accuracy"] == pytest.approx(matrix.accuracy)
    assert test["balanced_accuracy"] == pytest.approx(matrix.balanced_accuracy)
    assert test["per_class"]["disgust"]["recall"] == pytest.approx(float(matrix.recall[1]))
    assert test["per_class"]["fear"]["support"] == int(matrix.support[2])
    assert test["confusion"] == matrix.counts.tolist()


def test_card_round_trips_through_json() -> None:
    card = make_card()
    again = ExpressionModelCard.from_json_dict(as_json(card))
    assert again.to_json_dict() == card.to_json_dict()
    assert again.training == card.training
    assert again.interface == card.interface
    assert again.crop == card.crop


def as_v1(data: dict[str, object]) -> dict[str, object]:
    """The same card as v0.1.0 wrote it: schema /1, `face_crop.aligned`, no calibration."""
    old = copy.deepcopy(data)
    old["schema"] = CARD_SCHEMA_V1
    del old["calibration"]
    crop = cast("dict[str, object]", old["face_crop"])
    crop["aligned"] = crop.pop("alignment") == "eye-line"
    return old


@pytest.mark.parametrize("aligned", [False, True])
def test_an_aligned_policy_round_trips_as_eye_line(aligned: bool) -> None:  # noqa: FBT001 - parameter
    card = dataclasses.replace(make_card(), crop=FaceCropPolicy(scale=1.4, aligned=aligned))
    data = as_json(card)
    assert cast("dict[str, object]", data["face_crop"])["alignment"] == ("eye-line" if aligned else "none")
    assert ExpressionModelCard.from_json_dict(data).to_json_dict() == card.to_json_dict()


@pytest.mark.parametrize("aligned", [False, True])
def test_a_v1_card_is_still_read(aligned: bool) -> None:  # noqa: FBT001 - parameter
    card = dataclasses.replace(make_card(), crop=FaceCropPolicy(aligned=aligned))
    assert ExpressionModelCard.from_json_dict(as_v1(as_json(card))).to_json_dict() == card.to_json_dict()


def test_a_v1_card_with_v2_fields_is_refused() -> None:
    data = as_v1(as_json(make_card()))
    cast("dict[str, object]", data["face_crop"])["aligned"] = "no"
    with pytest.raises(InvalidValueError, match="aligned must be a boolean"):
        ExpressionModelCard.from_json_dict(data)


def test_a_calibrated_card_round_trips() -> None:
    """CRD-01: `calibration` is the fitted temperature and bias, or null."""
    calibration = Calibration(1.4, np.arange(CLASS_COUNT, dtype=np.float32) - 3, "takes/validation", 812)
    card = dataclasses.replace(make_card(), calibration=calibration)
    data = as_json(card)
    assert data["calibration"] == {
        "temperature": 1.4,
        "bias": [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0],
        "fitted_on": "takes/validation",
        "samples": 812,
    }
    again = ExpressionModelCard.from_json_dict(data)
    assert again.to_json_dict() == card.to_json_dict()
    assert again.calibration is not None
    assert as_v1(as_json(make_card())).get("calibration", "absent") == "absent"


def test_an_ill_formed_calibration_is_refused() -> None:
    data = as_json(make_card())
    data["calibration"] = {"temperature": -1.0, "bias": [0.0] * CLASS_COUNT, "fitted_on": "v", "samples": 3}
    with pytest.raises(InvalidValueError, match="temperature"):
        ExpressionModelCard.from_json_dict(data)


def test_a_card_without_calibration_is_refused() -> None:
    data = as_json(make_card())
    del data["calibration"]
    with pytest.raises(InvalidValueError, match="calibration is missing"):
        ExpressionModelCard.from_json_dict(data)


def _without(path: tuple[str, ...]) -> dict[str, object]:
    data = copy.deepcopy(as_json(make_card()))
    node: dict[str, object] = data
    for key in path[:-1]:
        child = node[key]
        assert isinstance(child, dict)
        node = cast("dict[str, object]", child)
    del node[path[-1]]
    return data


@pytest.mark.parametrize(
    "path",
    [
        ("model", "sha256"),
        ("input", "name"),
        ("face_crop", "scale"),
        ("training", "config"),
        ("test", "confusion"),
    ],
)
def test_a_missing_field_is_refused_by_name(path: tuple[str, ...]) -> None:
    with pytest.raises(InvalidValueError, match=path[-1]):
        ExpressionModelCard.from_json_dict(_without(path))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("schema", "vultus.expression-model-card/3"),
        ("schema", None),
        ("classes", [e.value for e in reversed(Expression)]),  # another class order (AD-012)
        ("classes", [e.value for e in Expression][:6]),
    ],
)
def test_another_schema_or_class_order_is_refused(key: str, value: object) -> None:
    data = as_json(make_card())
    data[key] = value
    with pytest.raises(InvalidValueError):
        ExpressionModelCard.from_json_dict(data)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("input", "layout", "NHWC"),
        ("input", "dtype", "uint8"),
        ("input", "shape", [None, 3, 48, 48]),
        ("output", "shape", [None, 8]),
        ("face_crop", "scale", "big"),
        ("face_crop", "alignment", "no"),
        ("face_crop", "alignment", True),
        ("training", "best_epoch", True),
        ("test", "confusion", [[0] * CLASS_COUNT] * (CLASS_COUNT - 1)),
        ("test", "confusion", [[0] * (CLASS_COUNT - 1)] * CLASS_COUNT),
        ("test", "confusion", [[-1] * CLASS_COUNT] * CLASS_COUNT),
        ("model", "sha256", "not-a-digest"),
    ],
)
def test_an_ill_typed_or_foreign_field_is_refused(section: str, key: str, value: object) -> None:
    data = as_json(make_card())
    part = data[section]
    assert isinstance(part, dict)
    part[key] = value
    with pytest.raises(InvalidValueError):
        ExpressionModelCard.from_json_dict(data)


coords = st.floats(min_value=-1e3, max_value=1e3)
sizes = st.floats(min_value=1.0, max_value=1e3)


@given(coords, coords, sizes, sizes, st.floats(min_value=0.5, max_value=3.0))
def test_crop_box_is_a_square_centred_on_the_face_scaled_from_its_longer_side(
    x: float, y: float, w: float, h: float, scale: float
) -> None:
    box = BoundingBox(x, y, x + w, y + h)
    crop = FaceCropPolicy(scale=scale).crop_box(box)
    assert crop.width == pytest.approx(scale * max(box.width, box.height))
    assert crop.height == pytest.approx(crop.width)
    assert crop.center == pytest.approx(box.center)


def test_default_crop_is_one_and_a_quarter_times_the_longer_side() -> None:
    crop = FaceCropPolicy().crop_box(BoundingBox(10, 20, 50, 100))  # 40 x 80, centre (30, 60)
    assert (crop.x1, crop.y1, crop.x2, crop.y2) == pytest.approx((-20, 10, 80, 110))


@pytest.mark.parametrize(
    "build",
    [
        lambda: FaceCropPolicy(scale=0.0),
        lambda: FaceCropPolicy(scale=float("inf")),
        lambda: ModelInterface(side=0),
        lambda: ModelInterface(input_name=""),
        lambda: ModelInterface(value_max=0.0),
    ],
)
def test_card_parts_reject_out_of_range_values(build: object) -> None:
    assert callable(build)
    with pytest.raises(InvalidValueError):
        build()
