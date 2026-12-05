"""The ONNX Runtime scorer and the file model store, on a real (tiny) ONNX model."""

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest

from tests.fakes import SHADE_STEP, NearestShadeScorer
from tests.learning.shade_model import write_shade_model
from tests.learning.test_model_card import make_card
from vultus.learning.adapters.model_store import FileModelStore, read_card
from vultus.learning.adapters.onnx_scorer import OnnxExpressionScorer
from vultus.learning.application.errors import ModelLoadError
from vultus.learning.domain import CLASS_COUNT

if TYPE_CHECKING:
    from vultus.learning.application.ports import ExpressionScorer, ExpressionTrainer, ModelStore

SHADES = np.stack([np.full((48, 48), SHADE_STEP * c, dtype=np.uint8) for c in range(CLASS_COUNT)])


def test_onnx_scorer_returns_probabilities_in_expression_order(tmp_path: Path) -> None:
    scorer = OnnxExpressionScorer(write_shade_model(tmp_path / "m.onnx"))
    scores = scorer.score(SHADES)
    assert scores.dtype == np.float32
    assert scores.shape == (CLASS_COUNT, CLASS_COUNT)
    assert np.allclose(scores.sum(axis=1), 1.0, atol=1e-5)
    assert scores.argmax(axis=1).tolist() == list(range(CLASS_COUNT))
    assert np.array_equal(scores.argmax(axis=1), NearestShadeScorer().score(SHADES).argmax(axis=1))


def test_onnx_scorer_takes_any_batch_size(tmp_path: Path) -> None:
    scorer = OnnxExpressionScorer(write_shade_model(tmp_path / "m.onnx"))
    assert scorer.score(SHADES[:1]).shape == (1, CLASS_COUNT)
    assert scorer.score(SHADES[:0]).shape == (0, CLASS_COUNT)


@pytest.mark.parametrize("content", [b"", b"not an onnx model"])
def test_onnx_scorer_refuses_a_file_that_is_not_a_model(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "broken.onnx"
    path.write_bytes(content)
    with pytest.raises(ModelLoadError, match=r"broken\.onnx"):
        OnnxExpressionScorer(path)


def test_onnx_scorer_refuses_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ModelLoadError):
        OnnxExpressionScorer(tmp_path / "missing.onnx")


def test_store_places_the_card_next_to_the_model_and_reads_it_back(tmp_path: Path) -> None:
    store = FileModelStore(tmp_path / "models")
    model = store.model_path("ferplus-cnn")
    assert model == tmp_path / "models" / "ferplus-cnn.onnx"
    assert model.parent.is_dir()
    model.write_bytes(b"weights")
    assert store.digest(model) == hashlib.sha256(b"weights").hexdigest()
    card = make_card()
    path = store.save_card(card)
    assert path == tmp_path / "models" / "ferplus-cnn.json"
    assert json.loads(path.read_text(encoding="utf-8")) == json.loads(json.dumps(card.to_json_dict()))
    assert read_card(path).to_json_dict() == card.to_json_dict()


def test_learning_fakes_and_adapters_implement_their_ports(tmp_path: Path) -> None:
    """PRT-02 for the M5 ports: pyright strict checks these assignments."""
    from tests.fakes import InMemoryModelStore, ScriptedTrainer  # noqa: PLC0415 - kept beside the check

    trainer: ExpressionTrainer = ScriptedTrainer([], make_card().training.summary)
    scorers: tuple[ExpressionScorer, ExpressionScorer] = (
        NearestShadeScorer(),
        OnnxExpressionScorer(write_shade_model(tmp_path / "m.onnx")),
    )
    stores: tuple[ModelStore, ModelStore] = (InMemoryModelStore(tmp_path), FileModelStore(tmp_path))
    assert trainer.versions
    assert len(scorers) == len(stores) == 2
