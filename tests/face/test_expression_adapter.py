"""XPR-01..06: the ONNX expression classifier crops, batches and reads faces as its model card says, and
refuses a card it cannot honour."""

import dataclasses
import inspect
import json
import math
from pathlib import Path
from typing import cast

import cv2
import numpy as np
import pytest

from tests.face.expression_models import CardEdit, face_at, painted_frame, write_expression_model
from tests.fakes import RecordingExpressionSession
from vultus.face.adapters.expression import (
    OnnxExpressionClassifier,
    open_expression_classifier,
    read_model_card,
)
from vultus.face.domain import Face
from vultus.learning.domain import Calibration, ExpressionModelCard, FaceCropPolicy, ModelInterface
from vultus.shared.adapters.files import sha256_of
from vultus.shared.adapters.onnx_runtime import CPU_ONLY, CUDA_FIRST
from vultus.shared.domain import CorruptModelError, Expression, Frame, MissingModelError

HINT = "run: vlts train"
RNG = np.random.default_rng(6)
NOISE = Frame(0, 0.0, RNG.integers(0, 256, (240, 320, 3), dtype=np.uint8))
"""Noise: a wrong grey conversion or interpolation gives different pixels."""
CENTRE = face_at(140, 100, 180, 150)  # 40 x 50: crop 62.5 px square, inside the frame
CORNER = face_at(0, 0, 30, 24)  # crop square reaches past the top-left corner (L-001)


def card(model: Path) -> ExpressionModelCard:
    return read_model_card(model)


def classifier(tmp_path: Path, session: RecordingExpressionSession) -> OnnxExpressionClassifier:
    return OnnxExpressionClassifier(session, card(write_expression_model(tmp_path)))


def expected_crop(frame: Frame, face: Face, side: int = 48) -> np.ndarray:
    """XPR-02 built independently: OpenCV's replicate border around the frame, the card's square, BT.601 grey,
    area resize."""
    box = FaceCropPolicy(scale=1.25).crop_box(face.box)
    size = max(1, math.floor(box.width + 0.5))  # nearest whole pixel, halves up (CRP-03)
    x, y = math.floor(box.center[0] - size / 2 + 0.5), math.floor(box.center[1] - size / 2 + 0.5)
    pad = 200
    bordered = cv2.copyMakeBorder(frame.image, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    square = bordered[pad + y : pad + y + size, pad + x : pad + x + size]
    grey = cv2.cvtColor(square, cv2.COLOR_BGR2GRAY)
    return cv2.resize(grey, (side, side), interpolation=cv2.INTER_AREA).astype(np.float32)


# --- classify ------------------------------------------------------------------------------------


def test_all_faces_of_a_frame_are_read_in_one_batched_call_in_their_order(tmp_path: Path) -> None:
    """XPR-01, XPR-02: one run, input `float32 [N, 1, 48, 48]`, rows in face order, card's preprocessing."""
    session = RecordingExpressionSession()

    predictions = classifier(tmp_path, session).classify(NOISE, [CENTRE, CORNER])

    assert len(predictions) == 2
    assert len(session.feeds) == 1
    assert session.output_names == [["scores"]]
    batch = session.feeds[0]["faces"]
    assert batch.dtype == np.float32
    assert batch.shape == (2, 1, 48, 48)
    np.testing.assert_array_equal(batch[0, 0], expected_crop(NOISE, CENTRE))
    np.testing.assert_array_equal(batch[1, 0], expected_crop(NOISE, CORNER))


def test_the_expectation_tells_the_right_preprocessing_from_plausible_wrong_ones() -> None:
    """Guard (L-011): on noise, RGB grey, linear resize and a clipped crop all give other pixels."""
    right = expected_crop(NOISE, CENTRE)
    square = NOISE.image[69:131, 129:191]
    rgb = cv2.resize(cv2.cvtColor(square, cv2.COLOR_RGB2GRAY), (48, 48), interpolation=cv2.INTER_AREA)
    linear = cv2.resize(cv2.cvtColor(square, cv2.COLOR_BGR2GRAY), (48, 48), interpolation=cv2.INTER_LINEAR)
    clipped = cv2.resize(
        cv2.cvtColor(NOISE.image[0:39, 0:42], cv2.COLOR_BGR2GRAY), (48, 48), interpolation=cv2.INTER_AREA
    )

    assert not np.array_equal(right, rgb.astype(np.float32))
    assert not np.array_equal(right, linear.astype(np.float32))
    assert not np.array_equal(expected_crop(NOISE, CORNER), clipped.astype(np.float32))


def test_pixels_are_scaled_to_the_cards_value_range(tmp_path: Path) -> None:
    """XPR-02: `[0, value_max]`."""
    session = RecordingExpressionSession()
    model = write_expression_model(tmp_path)
    unit = card(model)
    unit_card = ExpressionModelCard(
        unit.name,
        unit.model_file,
        unit.model_sha256,
        ModelInterface(value_max=1.0),
        unit.crop,
        unit.training,
        unit.test,
    )

    OnnxExpressionClassifier(session, unit_card).classify(NOISE, [CENTRE])

    np.testing.assert_allclose(session.feeds[0]["faces"][0, 0], expected_crop(NOISE, CENTRE) / 255, rtol=1e-6)


def test_no_faces_is_no_prediction_and_no_inference(tmp_path: Path) -> None:
    """XPR-01: empty in, empty out, ONNX Runtime not called."""
    session = RecordingExpressionSession()

    assert list(classifier(tmp_path, session).classify(NOISE, [])) == []
    assert session.feeds == []


def test_scores_of_the_wrong_shape_are_a_corrupt_model(tmp_path: Path) -> None:
    session = RecordingExpressionSession(lambda n: np.full((n + 1, 7), 1 / 7, np.float32))

    with pytest.raises(CorruptModelError, match=r"returned scores of shape \(3, 7\) for 2 faces"):
        classifier(tmp_path, session).classify(NOISE, [CENTRE, CORNER])


def test_the_real_onnx_model_reads_each_face_in_order_even_at_a_corner(tmp_path: Path) -> None:
    """XPR-01/02 end to end on ONNX Runtime: shade-coded faces, one at the frame's corner (L-001)."""
    frame = painted_frame(
        [
            (CENTRE, Expression.HAPPY),
            (CORNER, Expression.SURPRISE),
            (face_at(250, 150, 290, 200), Expression.ANGRY),
        ]
    )

    model = open_expression_classifier(write_expression_model(tmp_path), CPU_ONLY)
    predictions = model.classify(frame, [CORNER, CENTRE, face_at(250, 150, 290, 200)])

    assert [prediction.top for prediction in predictions] == [
        Expression.SURPRISE,
        Expression.HAPPY,
        Expression.ANGRY,
    ]
    assert all(prediction.confidence > 0.99 for prediction in predictions)


# --- open --------------------------------------------------------------------------------------------


def test_no_model_file_is_a_missing_model_with_the_train_hint(tmp_path: Path) -> None:
    """XPR-04."""
    model = tmp_path / "expression" / "ferplus-cnn.onnx"

    with pytest.raises(MissingModelError) as caught:
        open_expression_classifier(model, CPU_ONLY)

    assert str(caught.value) == f"expression model is not at {model}; {HINT}"


def section(data: dict[str, object], key: str) -> dict[str, object]:
    return cast("dict[str, object]", data[key])


def flip_last_digit(data: dict[str, object]) -> None:
    sha = cast("str", section(data, "model")["sha256"])
    section(data, "model")["sha256"] = sha[:-1] + ("0" if sha[-1] != "0" else "1")


BROKEN_CARDS: dict[str, tuple[CardEdit, str]] = {
    "classes": (lambda d: d.update(classes=[e.value for e in reversed(Expression)]), "classes must be"),
    "schema": (lambda d: d.update(schema="vultus.expression-model-card/3"), "unknown card schema"),
    "sha256": (flip_last_digit, "it is for a model with sha256"),
    "alignment": (lambda d: section(d, "face_crop").update(alignment="by-nose"), "'by-nose'"),
    "border": (lambda d: section(d, "face_crop").update(border="constant"), "border 'constant'"),
    "grey": (lambda d: section(d, "input").update(grey_conversion="BT.709"), "grey conversion 'BT.709'"),
    "resize": (lambda d: section(d, "input").update(resize="cv2.INTER_LINEAR"), "resize 'cv2.INTER_LINEAR'"),
    "input name": (lambda d: section(d, "input").update(name="pixels"), "no input 'pixels'"),
    "output name": (lambda d: section(d, "output").update(name="logits"), "no output 'logits'"),
    "side": (lambda d: section(d, "input").update(shape=[None, 1, 64, 64]), "not [N, 1, 64, 64]"),
}


@pytest.mark.parametrize("broken", BROKEN_CARDS, ids=str)
def test_a_card_the_adapter_cannot_honour_is_refused_naming_the_card_and_the_reason(
    tmp_path: Path, broken: str
) -> None:
    """XPR-03."""
    edit, reason = BROKEN_CARDS[broken]
    model = write_expression_model(tmp_path, edit=edit)

    with pytest.raises(CorruptModelError) as caught:
        open_expression_classifier(model, CPU_ONLY)

    message = str(caught.value)
    assert message.startswith(f"expression model card {tmp_path / 'ferplus-cnn.json'} cannot be used: ")
    assert reason in message
    assert message.endswith(HINT)


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (None, "it does not exist"),
        ("{not json", "it is not readable JSON"),
        ("[1, 2]", "it is not a JSON object"),
    ],
)
def test_a_missing_or_unreadable_card_is_refused(tmp_path: Path, content: str | None, reason: str) -> None:
    """XPR-03."""
    model = write_expression_model(tmp_path)
    card_file = tmp_path / "ferplus-cnn.json"
    if content is None:
        card_file.unlink()
    else:
        card_file.write_text(content, encoding="utf-8")

    with pytest.raises(CorruptModelError) as caught:
        open_expression_classifier(model, CPU_ONLY)

    assert str(caught.value).startswith(f"expression model card {card_file} cannot be used: {reason}")


def test_a_model_file_onnx_runtime_cannot_load_is_corrupt(tmp_path: Path) -> None:
    """XPR-05: the card matches the bytes, but they are not a model."""
    model = write_expression_model(tmp_path)
    model.write_bytes(b"not an onnx model")
    card_file = tmp_path / "ferplus-cnn.json"
    data = json.loads(card_file.read_text(encoding="utf-8"))
    data["model"]["sha256"] = sha256_of(model)
    card_file.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(CorruptModelError) as caught:
        open_expression_classifier(model, CPU_ONLY)

    assert str(caught.value).startswith(f"model ferplus-cnn at {model} cannot be loaded (")
    assert str(caught.value).endswith(HINT)


def test_sessions_ask_for_cuda_first_by_default() -> None:
    """XPR-06 (the real provider is checked by the heavy test)."""
    assert inspect.signature(open_expression_classifier).parameters["providers"].default == CUDA_FIRST


# --- calibration (CRD-02) ------------------------------------------------------------------------------

CALIBRATION = Calibration(2.0, np.array([0, 0, 0, 1.5, 0, 0, -1.5], dtype=np.float32), "takes/validation", 40)


def test_a_calibrated_card_turns_every_prediction_into_calibrated_scores(tmp_path: Path) -> None:
    session = RecordingExpressionSession()  # uniform probabilities: calibrated, softmax(bias) exactly
    calibrated = dataclasses.replace(card(write_expression_model(tmp_path)), calibration=CALIBRATION)

    predictions = OnnxExpressionClassifier(session, calibrated).classify(NOISE, [CENTRE, CORNER])

    expected = np.exp(CALIBRATION.bias) / np.exp(CALIBRATION.bias).sum()
    for prediction in predictions:
        np.testing.assert_allclose(prediction.scores, expected, atol=1e-6)
        assert prediction.top is Expression.HAPPY


def test_a_calibrated_card_on_disk_is_honoured_by_the_real_onnx_path(tmp_path: Path) -> None:
    plain_model = write_expression_model(tmp_path / "plain")
    plain = open_expression_classifier(plain_model, CPU_ONLY).classify(NOISE, [CENTRE])[0]
    model = write_expression_model(
        tmp_path / "calibrated", edit=lambda d: d.update(calibration=CALIBRATION.to_json_dict())
    )

    calibrated = open_expression_classifier(model, CPU_ONLY).classify(NOISE, [CENTRE])[0]

    np.testing.assert_allclose(calibrated.scores, CALIBRATION.apply(plain.scores[None, :])[0], atol=1e-6)
