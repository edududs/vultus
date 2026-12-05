"""TRN-02 seeding, TRN-03 weights, TRN-04 best epoch, EXP-01 interface, EXP-02/03 end to end — real PyTorch on
CPU (heavy). The shade-coded data is learnable: the tiny net climbs well above chance in a few epochs."""

import dataclasses
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch

from tests.fakes import SHADE_STEP, InMemoryLabelledDataset
from vultus.face.domain import ExpressionPrediction
from vultus.learning.adapters.files import sha256_of
from vultus.learning.adapters.model_store import FileModelStore, read_card
from vultus.learning.adapters.onnx_scorer import OnnxExpressionScorer
from vultus.learning.adapters.torch.network import Deployable, ExpressionNet
from vultus.learning.adapters.torch.trainer import TorchExpressionTrainer, weighted_loss
from vultus.learning.application.training import TrainingJob, train_model
from vultus.learning.domain import (
    CLASS_COUNT,
    EpochReport,
    LabelledArrays,
    LabelledSample,
    TrainingConfig,
    class_weights,
)
from vultus.shared.domain import Expression

pytestmark = pytest.mark.heavy
TINY = (8, 16)
CONFIG = TrainingConfig(epochs=8, batch_size=16, learning_rate=5e-3, seed=0)
"""With this seed the best validation epoch (7) is not the last one (8) — checked, not assumed, below."""


def shaded(per_class: int, seed: int) -> LabelledArrays:
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(CLASS_COUNT), per_class).astype(np.int64)
    noise = rng.normal(0, 6, (len(labels), 48, 48))
    return LabelledArrays(
        np.clip(SHADE_STEP * labels[:, None, None] + noise, 0, 255).astype(np.uint8), labels
    )


TRAIN, VALIDATION = shaded(12, 0), shaded(4, 1)
CHANCE = 1 / CLASS_COUNT


def fitted(seed: int = 0) -> TorchExpressionTrainer:
    trainer = TorchExpressionTrainer("cpu", widths=TINY)
    trainer.fit(TRAIN, VALIDATION, dataclasses.replace(CONFIG, seed=seed), lambda _: None)
    return trainer


def test_same_seed_same_data_on_cpu_gives_identical_exported_probabilities(tmp_path: Path) -> None:
    first, second = fitted(), fitted()
    first.export(tmp_path / "a.onnx")
    second.export(tmp_path / "b.onnx")
    a = OnnxExpressionScorer(tmp_path / "a.onnx").score(VALIDATION.images)
    b = OnnxExpressionScorer(tmp_path / "b.onnx").score(VALIDATION.images)
    assert np.array_equal(a, b)
    assert np.array_equal(first.predict(VALIDATION.images), second.predict(VALIDATION.images))


def test_another_seed_gives_other_weights() -> None:
    assert not np.array_equal(fitted(0).predict(VALIDATION.images), fitted(1).predict(VALIDATION.images))


def test_the_kept_weights_are_those_of_the_best_validation_epoch_not_the_last() -> None:
    reports: list[EpochReport] = []
    trainer = TorchExpressionTrainer("cpu", widths=TINY)
    summary = trainer.fit(TRAIN, VALIDATION, CONFIG, reports.append)
    assert [r.epoch for r in reports] == list(range(1, CONFIG.epochs + 1))
    best = max(reports, key=lambda r: r.val_accuracy)  # first of equals, like the trainer's strict `>`
    assert best.val_accuracy > 3 * CHANCE  # it learned
    assert reports[-1].val_accuracy < best.val_accuracy  # premise: keeping the last epoch would be wrong
    assert (summary.best_epoch, summary.best_val_accuracy) == (best.epoch, best.val_accuracy)
    predicted = trainer.predict(VALIDATION.images).argmax(axis=1)
    assert float((predicted == VALIDATION.labels).mean()) == pytest.approx(best.val_accuracy)


def test_the_deployable_model_scales_raw_pixels_normalises_and_applies_softmax() -> None:
    torch.manual_seed(0)  # pyright: ignore[reportUnknownMemberType] - loose stub
    net = ExpressionNet(TINY).eval()
    pixels = torch.tensor(VALIDATION.images[:5], dtype=torch.float32).unsqueeze(1)
    with torch.no_grad():
        expected = torch.softmax(net((pixels / 255.0 - 0.4) / 0.2), dim=1)
        actual = Deployable(net, mean=0.4, std=0.2).eval()(pixels)
    assert torch.allclose(actual, expected, atol=1e-6)
    assert torch.allclose(actual.sum(dim=1), torch.ones(5))


def test_the_loss_weighs_each_class_by_the_training_counts() -> None:
    skewed = LabelledArrays(TRAIN.images[:30], TRAIN.labels[:30])  # 12 angry, 12 disgust, 6 fear, none else
    loss = weighted_loss(skewed, CONFIG)
    expected = class_weights(skewed.counts(), CONFIG.class_weight_power)
    assert loss.weight is not None
    assert np.allclose(loss.weight.numpy(), expected)
    assert loss.weight[3] == 0  # absent class
    assert loss.label_smoothing == CONFIG.label_smoothing


def test_export_has_the_card_interface_and_scores_any_batch(tmp_path: Path) -> None:
    path = tmp_path / "m.onnx"
    fitted().export(path)
    graph = onnx.load(str(path)).graph  # pyright: ignore[reportUnknownMemberType] - loose onnx stub
    (faces,), (scores,) = graph.input, graph.output
    assert faces.name == "faces"
    assert scores.name == "scores"
    assert faces.type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    assert scores.type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    in_dims = faces.type.tensor_type.shape.dim
    out_dims = scores.type.tensor_type.shape.dim
    assert in_dims[0].dim_param  # symbolic batch
    assert [d.dim_value for d in in_dims[1:]] == [1, 48, 48]
    assert out_dims[0].dim_param
    assert out_dims[1].dim_value == CLASS_COUNT
    assert list(tmp_path.iterdir()) == [path]  # weights inside, no external data file
    scorer = OnnxExpressionScorer(path)
    for size in (1, 5):
        out = scorer.score(VALIDATION.images[:size])
        assert out.shape == (size, CLASS_COUNT)
        for row in out:
            ExpressionPrediction(row)  # M6's invariants: float32 probabilities summing to 1


def test_training_end_to_end_exports_a_matching_model_and_its_card(tmp_path: Path) -> None:
    def dataset(data: LabelledArrays) -> list[LabelledSample]:
        classes = tuple(Expression)
        return [LabelledSample(data.images[i], classes[int(data.labels[i])]) for i in range(len(data))]

    job = TrainingJob(
        "tiny", "shades", "shades/test",
        InMemoryLabelledDataset(dataset(TRAIN)),
        InMemoryLabelledDataset(dataset(VALIDATION)),
        InMemoryLabelledDataset(dataset(shaded(2, 2))),
        CONFIG,
    )  # fmt: skip
    store = FileModelStore(tmp_path)
    card = train_model(
        job,
        trainer=TorchExpressionTrainer("cpu", widths=TINY),
        scorer_for=OnnxExpressionScorer,
        store=store,
        on_epoch=lambda _: None,
    )
    saved = read_card(tmp_path / "tiny.json")
    assert saved.to_json_dict() == card.to_json_dict()
    assert saved.model_sha256 == sha256_of(tmp_path / "tiny.onnx")
    assert saved.test.confusion.total == 2 * CLASS_COUNT
    assert saved.test.confusion.accuracy > CHANCE
    assert dict(saved.training.versions)["torch"].startswith("2.")
    assert saved.training.summary.device == "cpu"
