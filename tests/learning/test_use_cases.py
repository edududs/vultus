"""EVL-03/04 `evaluate`, EXP-02 parity, TRN-04 ordering and EVL-05 card, with hand-written fakes."""

import dataclasses
import hashlib
from pathlib import Path

import numpy as np
import pytest

from tests.fakes import (
    SHADE_STEP,
    InMemoryLabelledDataset,
    InMemoryModelStore,
    NearestShadeScorer,
    RecordingDataset,
    ScriptedTrainer,
)
from vultus.learning.application.datasets import materialise
from vultus.learning.application.errors import EmptyDatasetError, ExportMismatchError
from vultus.learning.application.evaluation import evaluate, predict_classes
from vultus.learning.application.ports import ExpressionScorer
from vultus.learning.application.training import PARITY_SAMPLES, TrainingJob, check_parity, train_model
from vultus.learning.domain import (
    CLASS_COUNT,
    EpochReport,
    FaceCropPolicy,
    LabelledArrays,
    LabelledSample,
    ModelInterface,
    TrainingConfig,
    TrainingSummary,
)
from vultus.shared.domain import Expression, InvalidValueError

CLASSES = tuple(Expression)


def shaded(labels: list[int]) -> LabelledArrays:
    images = np.stack([np.full((48, 48), SHADE_STEP * label, dtype=np.uint8) for label in labels])
    return LabelledArrays(images, np.array(labels, dtype=np.int64))


def dataset(labels: list[int], shades: list[int] | None = None) -> InMemoryLabelledDataset:
    return InMemoryLabelledDataset(
        [
            LabelledSample(np.full((48, 48), SHADE_STEP * shade, dtype=np.uint8), CLASSES[label])
            for label, shade in zip(labels, shades or labels, strict=True)
        ]
    )


# --- evaluate ---------------------------------------------------------------------------------------


def test_evaluate_tallies_top1_predictions_against_labels() -> None:
    data = shaded([0, 1, 2, 3])
    data.labels[3] = 6  # labelled neutral, looks happy
    matrix = evaluate(NearestShadeScorer(), data)
    assert matrix.total == 4
    assert matrix.counts[6, 3] == 1
    assert matrix.accuracy == pytest.approx(0.75)


def test_evaluate_refuses_an_empty_dataset() -> None:
    empty = LabelledArrays(np.empty((0, 48, 48), dtype=np.uint8), np.empty(0, dtype=np.int64))
    with pytest.raises(EmptyDatasetError):
        evaluate(NearestShadeScorer(), empty)


def test_batched_prediction_equals_one_pass() -> None:
    images = shaded([0, 1, 2, 3, 4, 5, 6]).images
    assert predict_classes(NearestShadeScorer(), images, batch_size=2).tolist() == list(range(CLASS_COUNT))


class WrongShapeScorer:
    def score(self, images: np.ndarray) -> np.ndarray:
        return np.zeros((len(images), CLASS_COUNT - 1), dtype=np.float32)


def test_prediction_refuses_scores_of_the_wrong_shape() -> None:
    with pytest.raises(InvalidValueError):
        predict_classes(WrongShapeScorer(), shaded([0]).images)


def test_a_tie_goes_to_the_earliest_class() -> None:
    class TieScorer:
        def score(self, images: np.ndarray) -> np.ndarray:
            return np.full((len(images), CLASS_COUNT), 1 / CLASS_COUNT, dtype=np.float32)

    assert predict_classes(TieScorer(), shaded([5]).images).tolist() == [0]


# --- parity (EXP-02) --------------------------------------------------------------------------------


def probabilities(rows: list[list[float]]) -> np.ndarray:
    return np.array(rows, dtype=np.float32)


BASE = [[0.6, 0.4, 0, 0, 0, 0, 0], [0.1, 0.2, 0.7, 0, 0, 0, 0]]


def test_parity_accepts_differences_within_the_tolerance() -> None:
    check_parity(probabilities(BASE), probabilities(BASE) + np.float32(5e-5))


def test_parity_rejects_a_probability_beyond_the_tolerance_even_with_the_same_top1() -> None:
    with pytest.raises(ExportMismatchError, match="top-1 differs on 0 of 2"):
        check_parity(probabilities(BASE), probabilities(BASE) + np.float32(2e-4))


def test_parity_rejects_a_different_top1() -> None:
    flipped = [[0.4, 0.6, 0, 0, 0, 0, 0], BASE[1]]
    with pytest.raises(ExportMismatchError, match="top-1 differs on 1 of 2"):
        check_parity(probabilities(BASE), probabilities(flipped), tolerance=1.0)


def test_parity_rejects_another_shape() -> None:
    with pytest.raises(ExportMismatchError):
        check_parity(probabilities(BASE), probabilities(BASE[:1]))


# --- train_model ------------------------------------------------------------------------------------

SUMMARY = TrainingSummary(best_epoch=2, best_val_accuracy=0.9, epochs=3, device="cpu")


def job(log: list[str], test: InMemoryLabelledDataset | None = None) -> TrainingJob:
    return TrainingJob(
        name="tiny",
        dataset="shades",
        test_split="shades/test",
        train=RecordingDataset("train", dataset([0, 1, 2, 3, 4, 5, 6]), log),
        validation=RecordingDataset("validation", dataset([0, 3, 6]), log),
        test=RecordingDataset("test", test or dataset([1, 2, 6, 6], shades=[1, 2, 6, 3]), log),
        config=TrainingConfig(epochs=3, seed=5),
    )


def run(
    log: list[str],
    store: InMemoryModelStore,
    scorer: ExpressionScorer,
    test: InMemoryLabelledDataset | None = None,
) -> tuple[object, list[EpochReport]]:
    epochs: list[EpochReport] = []
    card = train_model(
        job(log, test),
        trainer=ScriptedTrainer(log, SUMMARY),
        scorer_for=lambda path: (log.append(f"load:{path.name}"), scorer)[1],
        store=store,
        on_epoch=epochs.append,
    )
    return card, epochs


def test_the_test_split_is_read_only_after_export_and_parity(tmp_path: Path) -> None:
    log: list[str] = []
    run(log, InMemoryModelStore(tmp_path), NearestShadeScorer())
    assert log == [
        "read:train",
        "read:validation",
        "fit:7:3",
        "export",
        "load:tiny.onnx",
        "predict:3",  # every validation sample when there are fewer than PARITY_SAMPLES
        "read:test",
    ]


def test_training_saves_a_card_describing_the_exported_model_and_its_test_metrics(tmp_path: Path) -> None:
    store = InMemoryModelStore(tmp_path)
    card, epochs = run([], store, NearestShadeScorer())
    assert store.cards == [card]
    saved = store.cards[0]
    assert saved.name == "tiny"
    assert saved.model_file == "tiny.onnx"
    assert saved.model_sha256 == hashlib.sha256(b"not really onnx").hexdigest()
    assert saved.interface == ModelInterface()
    assert saved.crop == FaceCropPolicy()
    assert saved.training.dataset == "shades"
    assert saved.training.config == TrainingConfig(epochs=3, seed=5)
    assert saved.training.summary == SUMMARY
    assert saved.training.versions == (("scripted", "1"),)
    assert saved.test.split == "shades/test"
    assert saved.test.confusion.total == 4
    assert saved.test.confusion.counts[6, 3] == 1  # the neutral sample shaded like happy
    assert saved.test.confusion.accuracy == pytest.approx(0.75)
    assert [report.epoch for report in epochs] == [1, 2, 3]


def test_parity_is_checked_on_the_first_256_validation_samples(tmp_path: Path) -> None:
    log: list[str] = []
    validation = dataset([3] * 256 + [6] * 44)  # the first 256 are happy, the rest neutral
    big = dataclasses.replace(job(log), validation=RecordingDataset("validation", validation, log))
    trainer = ScriptedTrainer(log, SUMMARY)
    train_model(
        big,
        trainer=trainer,
        scorer_for=lambda _: NearestShadeScorer(),
        store=InMemoryModelStore(tmp_path),
        on_epoch=lambda _: None,
    )
    assert PARITY_SAMPLES == 256  # EXP-02
    assert "predict:256" in log
    (seen,) = trainer.predicted
    assert np.array_equal(seen, materialise(validation).images[:256])


def test_a_mismatched_export_fails_before_the_test_split_is_read_and_saves_no_card(tmp_path: Path) -> None:
    log: list[str] = []
    store = InMemoryModelStore(tmp_path)
    with pytest.raises(ExportMismatchError):
        run(log, store, NearestShadeScorer(flip=True))
    assert "read:test" not in log
    assert store.cards == []


def test_training_refuses_empty_training_data(tmp_path: Path) -> None:
    log: list[str] = []
    empty = TrainingJob(
        name="tiny",
        dataset="shades",
        test_split="t",
        train=InMemoryLabelledDataset([]),
        validation=dataset([0]),
        test=dataset([0]),
        config=TrainingConfig(epochs=1),
    )
    with pytest.raises(EmptyDatasetError):
        train_model(
            empty,
            trainer=ScriptedTrainer(log, SUMMARY),
            scorer_for=lambda _: NearestShadeScorer(),
            store=InMemoryModelStore(tmp_path),
            on_epoch=lambda _: None,
        )
    assert log == []
