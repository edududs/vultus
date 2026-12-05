"""TRN-02 seeding, TRN-04 best epoch, EXP-01 interface, EXP-02/03 end to end — real PyTorch on CPU (heavy)."""

from pathlib import Path

import numpy as np
import onnx
import pytest

from tests.fakes import SHADE_STEP, InMemoryLabelledDataset
from vultus.face.domain import ExpressionPrediction
from vultus.learning.adapters.files import sha256_of
from vultus.learning.adapters.model_store import FileModelStore, read_card
from vultus.learning.adapters.onnx_scorer import OnnxExpressionScorer
from vultus.learning.adapters.torch.trainer import TorchExpressionTrainer
from vultus.learning.application.training import TrainingJob, train_model
from vultus.learning.domain import CLASS_COUNT, EpochReport, LabelledArrays, LabelledSample, TrainingConfig
from vultus.shared.domain import Expression

pytestmark = pytest.mark.heavy
TINY = (8, 16)
CONFIG = TrainingConfig(epochs=3, batch_size=16, seed=3)


def shaded(per_class: int, seed: int) -> LabelledArrays:
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(CLASS_COUNT), per_class).astype(np.int64)
    noise = rng.normal(0, 6, (len(labels), 48, 48))
    return LabelledArrays(
        np.clip(SHADE_STEP * labels[:, None, None] + noise, 0, 255).astype(np.uint8), labels
    )


TRAIN, VALIDATION = shaded(8, 0), shaded(3, 1)


def fitted(seed: int = 3, reports: list[EpochReport] | None = None) -> TorchExpressionTrainer:
    trainer = TorchExpressionTrainer("cpu", widths=TINY)
    trainer.fit(TRAIN, VALIDATION, TrainingConfig(epochs=3, batch_size=16, seed=seed), (reports or []).append)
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
    assert not np.array_equal(fitted(3).predict(VALIDATION.images), fitted(4).predict(VALIDATION.images))


def test_the_kept_epoch_is_the_one_with_the_best_validation_accuracy() -> None:
    reports: list[EpochReport] = []
    trainer = TorchExpressionTrainer("cpu", widths=TINY)
    summary = trainer.fit(TRAIN, VALIDATION, CONFIG, reports.append)
    assert [r.epoch for r in reports] == [1, 2, 3]
    best = max(reports, key=lambda r: r.val_accuracy)  # first of equals, like the trainer's strict `>`
    assert (summary.best_epoch, summary.best_val_accuracy) == (best.epoch, best.val_accuracy)
    predicted = trainer.predict(VALIDATION.images).argmax(axis=1)
    assert float((predicted == VALIDATION.labels).mean()) == pytest.approx(summary.best_val_accuracy)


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
    assert dict(saved.training.versions)["torch"].startswith("2.")
    assert saved.training.summary.device == "cpu"
