"""The owner's takes as the offline commands read them: split by take, faces prepared with `FacePixels`
(shared by `vlts calibrate`, `compare`, `collect study` and `train --collected`)."""

from dataclasses import dataclass
from pathlib import Path

from vultus.face.adapters.crop import FacePixels
from vultus.learning.adapters.takes import CollectedDataset, StoredTake, read_takes
from vultus.learning.application.datasets import Concatenated, Repeated, materialise
from vultus.learning.application.ports import LabelledDataset
from vultus.learning.application.training import TrainingJob
from vultus.learning.domain import (
    FaceCropPolicy,
    LabelledArrays,
    ModelInterface,
    TakeKey,
    TakeSplit,
    TrainingConfig,
    repeat_factor,
    split_takes,
)


@dataclass(frozen=True, slots=True)
class OwnerTakes:
    split: TakeSplit
    train: tuple[StoredTake, ...]
    validation: tuple[StoredTake, ...]
    test: tuple[StoredTake, ...]


def owner_takes(root: Path, seed: int) -> OwnerTakes:
    """The complete takes under `root`, split by take (refused with fewer than 3). Only take metadata is read:
    a take's faces are opened when a role's dataset is built, so the test takes stay unread in training."""
    takes = read_takes(root).takes
    split = split_takes((TakeKey(take.meta.id, take.meta.tags) for take in takes), seed)
    return OwnerTakes(
        split,
        tuple(take for take in takes if take.meta.id in split.train),
        tuple(take for take in takes if take.meta.id in split.validation),
        tuple(take for take in takes if take.meta.id in split.test),
    )


@dataclass(frozen=True, slots=True)
class OwnerFaces:
    """Faces of some takes as model input, with each face's take tags and size (frame pixels)."""

    data: LabelledArrays
    tags: tuple[tuple[str, ...], ...]
    face_px: tuple[float, ...]


def owner_faces(takes: tuple[StoredTake, ...], crop: FaceCropPolicy, interface: ModelInterface) -> OwnerFaces:
    dataset = CollectedDataset(takes, FacePixels(crop, interface))
    indices = range(len(dataset))
    return OwnerFaces(
        materialise(dataset),
        tuple(dataset.tags_of(i) for i in indices),
        tuple(dataset.face_px_of(i) for i in indices),
    )


def owner_dataset(takes: tuple[StoredTake, ...], crop: FaceCropPolicy) -> CollectedDataset:
    return CollectedDataset(takes, FacePixels(crop))


FERPLUS_DATASET = "FER2013 images + FER+ majority labels"


@dataclass(frozen=True, slots=True)
class OwnTraining:
    """`--collected`: the owner's takes under `root`, their share of training, crop and split seed."""

    root: Path
    share: float
    crop: FaceCropPolicy
    split_seed: int


def with_own_takes(  # noqa: PLR0913 - the run's parts, each named
    own: OwnTraining,
    *,
    name: str,
    train: LabelledDataset,
    validation: LabelledDataset,
    test: LabelledDataset,
    config: TrainingConfig,
) -> TrainingJob:
    """FTN-01/02: FER+ train + the train takes repeated `k` times; FER+ valid + the validation takes; FER+
    test. The test takes are split off but never opened."""
    takes = owner_takes(own.root, own.split_seed)
    own_train = owner_dataset(takes.train, own.crop)
    repeats = repeat_factor(own.share, len(train), len(own_train))
    split = takes.split
    dataset = (
        f"{FERPLUS_DATASET} + own takes {', '.join(split.train)} x{repeats} (validation adds "
        f"{', '.join(split.validation)}; split seed {own.split_seed})"
    )
    return TrainingJob(
        name,
        dataset,
        "ferplus/test",
        Concatenated([train, Repeated(own_train, repeats)]),
        Concatenated([validation, owner_dataset(takes.validation, own.crop)]),
        test,
        config,
        own.crop,
    )
