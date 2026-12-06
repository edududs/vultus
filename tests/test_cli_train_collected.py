"""FTN-01..03: `vlts train --collected` — FER+ plus the owner's train takes, validation adds the validation
takes, and the test takes are split off but never opened."""

from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from tests.own_takes import SHOWN, write_tagged_takes
from vultus.cli.app import app
from vultus.cli.learning import Source, training_job
from vultus.cli.own_data import OwnTraining
from vultus.face.adapters.crop import FacePixels
from vultus.learning.adapters.npz_dataset import save_split
from vultus.learning.adapters.takes import CollectedDataset, read_takes
from vultus.learning.application.datasets import materialise
from vultus.learning.application.errors import DatasetError
from vultus.learning.application.training import TrainingJob
from vultus.learning.domain import (
    MODEL_SIDE,
    FaceCropPolicy,
    LabelledArrays,
    TakeKey,
    TrainingConfig,
    repeat_factor,
    split_takes,
)
from vultus.shared.domain import Expression

runner = CliRunner(env={"COLUMNS": "200"})
FACES_PER_TAKE = 3 * len(SHOWN)


def write_ferplus(folder: Path, per_class: int) -> Path:
    labels = np.repeat(np.arange(len(Expression)), per_class).astype(np.int64)
    images = np.stack([np.full((MODEL_SIDE, MODEL_SIDE), 20 + 30 * label, np.uint8) for label in labels])
    for split in ("train", "valid", "test"):
        save_split(folder / f"{split}.npz", LabelledArrays(images, labels))
    return folder


@pytest.fixture
def data(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "collect"
    write_tagged_takes(root)
    return root, write_ferplus(tmp_path / "ferplus", per_class=4)


def job_for(ferplus: Path, root: Path, share: float = 0.5, crop: FaceCropPolicy | None = None) -> TrainingJob:
    own = OwnTraining(root, share, crop or FaceCropPolicy(scale=1.4, aligned=True), split_seed=0)
    return training_job(
        source=Source.FERPLUS, path=ferplus, val_path=None, val_fraction=0.1, test_path=None,
        name="mine", config=TrainingConfig(), own=own,
    )  # fmt: skip


def corrupt(folder: Path) -> None:
    """Every face sidecar of a take becomes unreadable: opening the take now fails loudly."""
    for sidecar in folder.glob("*/*.json"):
        sidecar.write_text("not json", encoding="utf-8")


def test_the_test_takes_are_never_opened_and_validation_adds_the_validation_takes(
    data: tuple[Path, Path],
) -> None:
    root, ferplus = data
    takes = read_takes(root).takes
    split = split_takes([TakeKey(t.meta.id, t.meta.tags) for t in takes], 0)
    for take in takes:
        if take.meta.id in split.test:
            corrupt(take.folder)

    job = job_for(ferplus, root)
    train, validation = materialise(job.train), materialise(job.validation)

    fer = 4 * len(Expression)
    k = repeat_factor(0.5, fer, len(split.train) * FACES_PER_TAKE)
    assert len(train) == fer + k * len(split.train) * FACES_PER_TAKE
    assert len(validation) == fer + len(split.validation) * FACES_PER_TAKE
    assert job.crop == FaceCropPolicy(scale=1.4, aligned=True)  # FTN-02: the card records it
    assert job.test_split == "ferplus/test"
    assert all(take_id in job.dataset for take_id in (*split.train, *split.validation))
    assert not any(take_id in job.dataset for take_id in split.test)
    assert f"x{k}" in job.dataset
    assert "split seed 0" in job.dataset
    crop = FaceCropPolicy(scale=1.4, aligned=True)
    for role, arrays in ((split.validation, validation), (split.train, train)):  # which takes, not how many
        own = materialise(CollectedDataset([t for t in takes if t.meta.id in role], FacePixels(crop)))
        np.testing.assert_array_equal(arrays.images[fer : fer + len(own)], own.images)
        np.testing.assert_array_equal(arrays.labels[fer : fer + len(own)], own.labels)
    for take in takes:  # the corruption is real: opening a test take would have raised
        if take.meta.id in split.test:
            with pytest.raises(DatasetError):
                take.faces()


def test_same_inputs_give_the_same_arrays(data: tuple[Path, Path]) -> None:
    """FTN-03 (NFR-07)."""
    root, ferplus = data
    first, second = job_for(ferplus, root), job_for(ferplus, root)
    for a, b in ((first.train, second.train), (first.validation, second.validation)):
        x, y = materialise(a), materialise(b)
        np.testing.assert_array_equal(x.images, y.images)
        np.testing.assert_array_equal(x.labels, y.labels)


def test_the_owner_faces_follow_fer_plus_in_training(data: tuple[Path, Path]) -> None:
    root, ferplus = data
    train = materialise(job_for(ferplus, root).train)
    fer = 4 * len(Expression)
    own_labels = set(train.labels[fer:].tolist())
    assert own_labels == {tuple(Expression).index(expression) for expression in SHOWN}


def test_collected_with_a_folder_source_is_refused(data: tuple[Path, Path]) -> None:
    root, _ = data
    with pytest.raises(DatasetError, match="--source ferplus"):
        training_job(
            source=Source.FOLDER, path=root, val_path=None, val_fraction=0.1, test_path=None,
            name="mine", config=TrainingConfig(), own=OwnTraining(root, 0.2, FaceCropPolicy(), 0),
        )  # fmt: skip


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--collected-share", "0"], "must be in (0, 0.9]"),
        (["--collected-share", "0.95"], "must be in (0, 0.9]"),
        (["--crop-scale", "0"], "scale must be finite and > 0"),
    ],
)
def test_impossible_collected_options_exit_2(data: tuple[Path, Path], args: list[str], message: str) -> None:
    root, ferplus = data
    result = runner.invoke(app, ["train", "--path", str(ferplus), "--collected", str(root), *args])
    assert result.exit_code == 2, result.output
    assert message in result.output


@pytest.mark.heavy
def test_one_epoch_on_fer_plus_and_takes_writes_a_v2_card_with_the_policy(
    data: tuple[Path, Path], tmp_path: Path
) -> None:
    import json  # noqa: PLC0415

    root, ferplus = data
    args = [
        "train", "--path", str(ferplus), "--collected", str(root), "--crop-scale", "1.4", "--align",
        "--epochs", "1", "--batch-size", "16", "--device", "cpu",
        "--name", "own", "--models", str(tmp_path / "m"),
    ]  # fmt: skip
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    card = json.loads((tmp_path / "m" / "own.json").read_text(encoding="utf-8"))
    assert card["schema"].endswith("/2")
    assert (card["face_crop"]["scale"], card["face_crop"]["alignment"]) == (1.4, "eye-line")
    assert "own takes" in card["training"]["dataset"]
