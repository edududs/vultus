"""The expression classifier: the exported CNN on ONNX Runtime, fed as its model card says (XPR-01..06).

The model is trained locally (`vlts train`), not pulled: it is found by path, and the card beside it
(`<model>.json`) is the preprocessing contract. A card that does not match the model or asks for
preprocessing this adapter does not implement is refused rather than guessed at.
"""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

import cv2
import numpy as np

from vultus.face.domain import ExpressionPrediction, Face, pixel_square, replicate_crop
from vultus.learning.domain import CLASS_COUNT, ExpressionModelCard, ModelInterface
from vultus.shared.adapters.files import sha256_of
from vultus.shared.adapters.onnx_runtime import CUDA_FIRST, OnnxSession, open_session
from vultus.shared.domain import CorruptModelError, Frame, InvalidValueError, MissingModelError

TRAIN_HINT = "run: vlts train"
DEFAULT_EXPRESSION_MODEL = Path("expression/ferplus-cnn.onnx")
"""Where `vlts train` puts its model by default, relative to the models directory."""

IMPLEMENTED = ModelInterface()
"""The grey conversion and resize this adapter performs, named as the trainer names them on the card."""
REPLICATE = "replicate"
_PIXEL_MAX = 255.0


class OnnxExpressionClassifier:
    """Crops each face as the card says, batches the crops and reads them in one ONNX Runtime call."""

    def __init__(self, session: OnnxSession, card: ExpressionModelCard) -> None:
        self._session = session
        self._card = card
        self._scale = card.interface.value_max / _PIXEL_MAX

    @property
    def card(self) -> ExpressionModelCard:
        return self._card

    def classify(self, frame: Frame, faces: Sequence[Face]) -> Sequence[ExpressionPrediction]:
        if not faces:
            return []
        interface, crop = self._card.interface, self._card.crop
        side = interface.side
        batch = np.empty((len(faces), 1, side, side), dtype=np.float32)
        for row, face in enumerate(faces):
            pixels = replicate_crop(frame.image, pixel_square(crop.crop_box(face.box)))
            grey = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
            batch[row, 0] = cv2.resize(grey, (side, side), interpolation=cv2.INTER_AREA)
        batch *= self._scale
        outputs = self._session.run([interface.output_name], {interface.input_name: batch})
        scores = np.asarray(outputs[0], dtype=np.float32)
        if scores.shape != (len(faces), CLASS_COUNT):
            msg = f"model {self._card.name} returned scores of shape {scores.shape} for {len(faces)} faces"
            raise CorruptModelError(msg)
        return [ExpressionPrediction(row) for row in scores]


def card_path(model: Path) -> Path:
    return model.with_suffix(".json")


def read_model_card(model: Path) -> ExpressionModelCard:
    """The card beside `model`; `CorruptModelError` naming the card and why it cannot be used."""
    path = card_path(model)
    if not path.is_file():
        raise _unusable(path, "it does not exist")
    try:
        data: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise _unusable(path, f"it is not readable JSON ({error})") from error
    if not isinstance(data, dict):
        raise _unusable(path, "it is not a JSON object")
    try:
        return ExpressionModelCard.from_json_dict(cast("Mapping[str, object]", data))
    except InvalidValueError as error:
        raise _unusable(path, str(error)) from error


def card_problems(card: ExpressionModelCard, model_sha256: str) -> list[str]:
    """Why this adapter cannot honour `card` for a model file with `model_sha256`; empty when it can."""
    problems: list[str] = []
    if card.model_sha256 != model_sha256:
        problems.append(f"it is for a model with sha256 {card.model_sha256}, not {model_sha256}")
    if card.crop.aligned:
        problems.append("it asks for aligned faces, which are not implemented")
    if card.crop.border != REPLICATE:
        problems.append(f"it asks for border {card.crop.border!r}, only {REPLICATE!r} is implemented")
    if card.interface.grey_conversion != IMPLEMENTED.grey_conversion:
        problems.append(f"it asks for grey conversion {card.interface.grey_conversion!r}")
    if card.interface.resize != IMPLEMENTED.resize:
        problems.append(f"it asks for resize {card.interface.resize!r}")
    return problems


def tensor_problems(interface: ModelInterface, session: OnnxSession) -> list[str]:
    """Where the card's tensors disagree with the graph's."""
    inputs = {node.name: node for node in session.get_inputs()}
    outputs = {node.name for node in session.get_outputs()}
    problems: list[str] = []
    if interface.input_name not in inputs:
        problems.append(f"the model has no input {interface.input_name!r} (it has {sorted(inputs)})")
    elif list(inputs[interface.input_name].shape)[1:] != [1, interface.side, interface.side]:
        shape = list(inputs[interface.input_name].shape)
        problems.append(f"the model input is {shape}, not [N, 1, {interface.side}, {interface.side}]")
    if interface.output_name not in outputs:
        problems.append(f"the model has no output {interface.output_name!r} (it has {sorted(outputs)})")
    return problems


def open_expression_classifier(
    model: Path, providers: Sequence[str] = CUDA_FIRST
) -> OnnxExpressionClassifier:
    """The classifier on `model` and its card: `MissingModelError` when there is no model file,
    `CorruptModelError` when the card or the file cannot be used."""
    if not model.is_file():
        msg = f"expression model is not at {model}; {TRAIN_HINT}"
        raise MissingModelError(msg)
    card = read_model_card(model)
    if problems := card_problems(card, sha256_of(model)):
        raise _unusable(card_path(model), "; ".join(problems))
    session = open_session(model, name=card.name, hint=TRAIN_HINT, providers=providers)
    if problems := tensor_problems(card.interface, session):
        raise _unusable(card_path(model), "; ".join(problems))
    return OnnxExpressionClassifier(session, card)


def _unusable(path: Path, reason: str) -> CorruptModelError:
    return CorruptModelError(f"expression model card {path} cannot be used: {reason}; {TRAIN_HINT}")
