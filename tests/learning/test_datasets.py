"""DSC-01 `LabelledDataset` contract (fake, npz, folder, subset); FLD, DAT-05 and `materialise` specifics."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from tests.fakes import InMemoryLabelledDataset
from vultus.learning.adapters.image_folder import ImageFolderDataset
from vultus.learning.adapters.npz_dataset import NpzLabelledDataset, save_split
from vultus.learning.application.datasets import Concatenated, Repeated, Subset, materialise
from vultus.learning.application.errors import DatasetError
from vultus.learning.application.ports import LabelledDataset
from vultus.learning.domain import LabelledArrays, LabelledSample
from vultus.shared.domain import Expression, InvalidValueError

LABELS = (Expression.HAPPY, Expression.SAD, Expression.HAPPY, Expression.NEUTRAL, Expression.ANGRY)


def tile(value: int, shape: tuple[int, ...] = (48, 48)) -> np.ndarray:
    return np.full(shape, value, dtype=np.uint8)


def write_image(path: Path, image: np.ndarray) -> None:
    """Synthetic pixels only, never a face (AD-010)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image)
    assert ok
    encoded.tofile(path)


def folder_of(root: Path) -> Path:
    for i, label in enumerate(LABELS):
        write_image(root / label.value / f"{i:02d}.png", tile(10 * i))
    return root


# --- Contract (DSC-01): one class, every implementation -------------------------------------------


class LabelledDatasetContract:
    """What every `LabelledDataset` promises. Subclasses provide `dataset` holding the five `LABELS`."""

    def test_length_is_the_number_of_samples(self, dataset: LabelledDataset) -> None:
        assert len(dataset) == len(LABELS)

    def test_every_valid_index_gives_a_sample_labelled_within_classes(self, dataset: LabelledDataset) -> None:
        labels: list[Expression] = []
        for index in range(len(dataset)):
            sample = dataset[index]
            assert isinstance(sample, LabelledSample)
            assert sample.label in dataset.classes
            labels.append(sample.label)
        assert sorted(labels) == sorted(LABELS)

    @pytest.mark.parametrize("offset", [0, 1, 100])
    def test_index_at_or_past_the_end_raises_index_error(self, dataset: LabelledDataset, offset: int) -> None:
        with pytest.raises(IndexError):
            dataset[len(dataset) + offset]

    @pytest.mark.parametrize("index", [-1, -5])
    def test_negative_index_raises_index_error(self, dataset: LabelledDataset, index: int) -> None:
        with pytest.raises(IndexError):
            dataset[index]

    def test_classes_follow_expression_order(self, dataset: LabelledDataset) -> None:
        order = list(Expression)
        assert list(dataset.classes) == sorted(dataset.classes, key=order.index)
        assert len(set(dataset.classes)) == len(dataset.classes)

    def test_repeated_reads_are_equal(self, dataset: LabelledDataset) -> None:
        for index in range(len(dataset)):
            first, second = dataset[index], dataset[index]
            assert first.label is second.label
            assert np.array_equal(first.image, second.image)


class TestInMemoryDataset(LabelledDatasetContract):
    @pytest.fixture
    def dataset(self) -> LabelledDataset:
        return InMemoryLabelledDataset([LabelledSample(tile(i), label) for i, label in enumerate(LABELS)])


class TestNpzDataset(LabelledDatasetContract):
    @pytest.fixture
    def dataset(self, tmp_path: Path) -> LabelledDataset:
        index = {e: i for i, e in enumerate(Expression)}
        images = np.stack([tile(i) for i in range(len(LABELS))])
        labels = np.array([index[label] for label in LABELS], dtype=np.int64)
        save_split(tmp_path / "train.npz", LabelledArrays(images, labels))
        return NpzLabelledDataset(tmp_path / "train.npz")


class TestImageFolderDataset(LabelledDatasetContract):
    @pytest.fixture
    def dataset(self, tmp_path: Path) -> LabelledDataset:
        return ImageFolderDataset(folder_of(tmp_path))


class TestSubset(LabelledDatasetContract):
    @pytest.fixture
    def dataset(self) -> LabelledDataset:
        extra = [LabelledSample(tile(99), Expression.FEAR)]
        parent = InMemoryLabelledDataset(
            [*extra, *(LabelledSample(tile(i), label) for i, label in enumerate(LABELS))]
        )
        return Subset(parent, [5, 4, 3, 2, 1])


# --- Image folder (FLD-01..05) ----------------------------------------------------------------------


def test_folder_lists_images_with_any_case_extension_sorted_by_relative_path(tmp_path: Path) -> None:
    write_image(tmp_path / "sad" / "b.PNG", tile(2))
    write_image(tmp_path / "happy" / "z.jpeg", tile(3))
    write_image(tmp_path / "happy" / "a.JPG", tile(1))
    (tmp_path / "happy" / "notes.txt").write_text("not an image")
    (tmp_path / "loose.png").write_bytes(b"outside any expression folder")
    dataset = ImageFolderDataset(tmp_path)
    assert [dataset[i].label for i in range(len(dataset))] == [
        Expression.HAPPY,
        Expression.HAPPY,
        Expression.SAD,
    ]
    assert [int(dataset[i].image[0, 0]) for i in range(len(dataset))] == [1, 3, 2]  # happy/a, happy/z, sad/b


def test_folder_rejects_a_sub_folder_that_is_not_an_expression(tmp_path: Path) -> None:
    folder_of(tmp_path)
    (tmp_path / "happpy").mkdir()
    with pytest.raises(DatasetError, match="happpy"):
        ImageFolderDataset(tmp_path)


@pytest.mark.parametrize("folder", ["", "happy"])
def test_folder_without_images_is_an_empty_dataset(tmp_path: Path, folder: str) -> None:
    (tmp_path / folder).mkdir(exist_ok=True)
    with pytest.raises(DatasetError, match="empty dataset"):
        ImageFolderDataset(tmp_path)


def test_folder_root_must_exist(tmp_path: Path) -> None:
    with pytest.raises(DatasetError):
        ImageFolderDataset(tmp_path / "missing")


@pytest.mark.parametrize("content", [b"", b"definitely not a png"])
def test_undecodable_file_fails_when_read_naming_it(tmp_path: Path, content: bytes) -> None:
    (tmp_path / "fear").mkdir()
    (tmp_path / "fear" / "broken.png").write_bytes(content)
    dataset = ImageFolderDataset(tmp_path)
    with pytest.raises(DatasetError, match=r"broken\.png"):
        dataset[0]


def test_colour_images_of_any_size_become_48_grey_by_bt601_and_area_resize(tmp_path: Path) -> None:
    blue = np.zeros((100, 80, 3), dtype=np.uint8)
    blue[..., 0] = 255  # BGR: pure blue
    write_image(tmp_path / "surprise" / "big.png", blue)
    sample = ImageFolderDataset(tmp_path)[0]
    assert sample.image.shape == (48, 48)
    assert sample.image.dtype == np.uint8
    assert np.all(sample.image == 29)  # round(0.114 * 255): BT.601 luma of pure blue


def test_folder_classes_are_the_expressions_present(tmp_path: Path) -> None:
    assert ImageFolderDataset(folder_of(tmp_path)).classes == (
        Expression.ANGRY,
        Expression.HAPPY,
        Expression.SAD,
        Expression.NEUTRAL,
    )


# --- Prepared splits (DAT-05) and materialise -------------------------------------------------------


def test_prepared_split_classes_are_all_expressions(tmp_path: Path) -> None:
    save_split(tmp_path / "s.npz", LabelledArrays(tile(0, (1, 48, 48)), np.array([1], dtype=np.int64)))
    dataset = NpzLabelledDataset(tmp_path / "s.npz")
    assert dataset.classes == tuple(Expression)
    assert dataset[0].label is Expression.DISGUST
    assert not list(tmp_path.glob("*.part.npz"))


@pytest.mark.parametrize("content", [None, {"images": np.zeros((1, 48, 48), dtype=np.uint8)}])
def test_a_file_that_is_not_a_prepared_split_is_refused(tmp_path: Path, content: object) -> None:
    path = tmp_path / "bad.npz"
    if content is None:
        path.write_bytes(b"garbage")
    else:
        np.savez(path, images=np.zeros((1, 48, 48), dtype=np.uint8))
    with pytest.raises(DatasetError, match=r"bad\.npz"):
        NpzLabelledDataset(path)


def test_materialise_stacks_samples_with_expression_indices() -> None:
    samples = [LabelledSample(tile(i), label) for i, label in enumerate(LABELS)]
    data = materialise(InMemoryLabelledDataset(samples))
    assert data.labels.tolist() == [3, 4, 3, 6, 0]
    assert data.images[:, 0, 0].tolist() == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("image", [tile(0, (47, 48)), tile(0, (48, 48, 3))])
def test_materialise_refuses_samples_not_in_model_shape(image: np.ndarray) -> None:
    dataset = InMemoryLabelledDataset(
        [LabelledSample(tile(0), Expression.SAD), LabelledSample(image, Expression.SAD)]
    )
    with pytest.raises(InvalidValueError, match="sample 1"):
        materialise(dataset)


def test_subset_refuses_indices_outside_its_parent() -> None:
    parent = InMemoryLabelledDataset([LabelledSample(tile(0), Expression.SAD)])
    with pytest.raises(InvalidValueError):
        Subset(parent, [0, 1])


# --- views for training on FER+ plus the owner's takes (FTN-01) ------------------------------------------


def labelled(*labels: Expression) -> InMemoryLabelledDataset:
    return InMemoryLabelledDataset([LabelledSample(tile(i), label) for i, label in enumerate(labels)])


def test_concatenated_reads_its_parts_in_order() -> None:
    first, second = labelled(Expression.HAPPY, Expression.SAD), labelled(Expression.FEAR)
    joined = Concatenated([first, InMemoryLabelledDataset([]), second])
    assert len(joined) == 3
    assert [joined[i].label for i in range(3)] == [Expression.HAPPY, Expression.SAD, Expression.FEAR]
    np.testing.assert_array_equal(joined[2].image, second[0].image)
    for index in (-1, 3):
        with pytest.raises(IndexError):
            joined[index]


def test_repeated_passes_over_the_same_samples() -> None:
    base = labelled(Expression.HAPPY, Expression.SAD)
    repeated = Repeated(base, 3)
    assert len(repeated) == 6
    assert [repeated[i].label for i in range(6)] == [Expression.HAPPY, Expression.SAD] * 3
    np.testing.assert_array_equal(repeated[4].image, base[0].image)
    with pytest.raises(IndexError):
        repeated[6]
    with pytest.raises(InvalidValueError):
        Repeated(base, 0)


def test_views_are_deterministic_when_materialised_twice() -> None:
    """FTN-03: same inputs, same arrays in the same order."""
    view = Concatenated([labelled(Expression.ANGRY), Repeated(labelled(Expression.SAD, Expression.FEAR), 2)])
    first, second = materialise(view), materialise(view)
    np.testing.assert_array_equal(first.images, second.images)
    np.testing.assert_array_equal(first.labels, second.labels)
    assert first.labels.tolist() == [0, 4, 2, 4, 2]
