"""DAT-01..04 on synthetic stand-ins for the FER2013 parquet files and the FER+ vote CSV."""

import csv
import hashlib
import json
from pathlib import Path
from typing import BinaryIO

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from vultus.learning.adapters.ferplus import PinnedFile, fetch, prepare
from vultus.learning.adapters.npz_dataset import NpzLabelledDataset
from vultus.learning.application.errors import DatasetError
from vultus.learning.domain import FERPLUS_COLUMNS
from vultus.shared.domain import Expression

# (FER2013 original label, FER+ votes in FERPLUS_COLUMNS order) per row, per split
ROWS = {
    "train": [
        (6, [6, 0, 0, 0, 0, 0, 0, 0, 0, 0]),  # neutral
        (3, [0, 8, 0, 0, 0, 0, 0, 0, 0, 0]),  # happy
        (0, [4, 0, 0, 1, 3, 2, 0, 0, 0, 0]),  # no majority
        (2, [0, 0, 0, 0, 0, 0, 0, 0, 0, 10]),  # not a face
    ],
    "valid": [(0, [0, 0, 0, 0, 9, 0, 0, 0, 0, 0]), (4, [0, 0, 0, 0, 0, 0, 0, 7, 0, 0])],  # angry, contempt
    "test": [(1, [0, 0, 0, 0, 0, 5, 0, 0, 0, 0]), (5, [0, 0, 0, 0, 0, 0, 0, 0, 6, 0])],  # disgust, unknown
}
USAGE = {"train": "Training", "valid": "PublicTest", "test": "PrivateTest"}
OFFSET = {"train": 0, "valid": 100, "test": 200}


def pixels(split: str, row: int) -> np.ndarray:
    return np.full((48, 48), OFFSET[split] + 10 * row, dtype=np.uint8)


def write_parquet(path: Path, labels: list[int], images: list[np.ndarray]) -> None:
    """Like the mirror: 48x48 PNGs stored as RGB with equal channels, in a {bytes, path} struct."""
    cells = [
        {"bytes": cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))[1].tobytes(), "path": None}
        for image in images
    ]
    image_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    columns = {"label": pa.array(labels, pa.int64()), "image": pa.array(cells, image_type)}
    table = pa.table(columns)  # pyright: ignore[reportUnknownMemberType] - stub leaves IO[...] unparametrised
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)  # pyright: ignore[reportUnknownMemberType] - stub leaves IO[...] unparametrised


def write_raw(raw: Path, rows: dict[str, list[tuple[int, list[int]]]] = ROWS) -> Path:
    for split, split_rows in rows.items():
        write_parquet(
            raw / f"fer2013-hf/{split}.parquet",
            [label for label, _ in split_rows],
            [pixels(split, i) for i in range(len(split_rows))],
        )
    (raw / "ferplus").mkdir(parents=True, exist_ok=True)
    with (raw / "ferplus/fer2013new.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Usage", "Image name", *FERPLUS_COLUMNS])
        for split, split_rows in rows.items():
            for i, (_, votes) in enumerate(split_rows):
                writer.writerow([USAGE[split], f"fer{i:07d}.png", *votes])
    return raw


# --- prepare ----------------------------------------------------------------------------------------


def test_prepare_keeps_majority_rows_with_their_pixels_and_expression_labels(tmp_path: Path) -> None:
    prepare(write_raw(tmp_path / "raw"), tmp_path / "out")
    expected = {
        "train": [(Expression.NEUTRAL, 0), (Expression.HAPPY, 1)],
        "valid": [(Expression.ANGRY, 0)],
        "test": [(Expression.DISGUST, 0)],
    }
    for split, rows in expected.items():
        dataset = NpzLabelledDataset(tmp_path / "out" / f"{split}.npz")
        assert dataset.classes == tuple(Expression)  # DAT-05
        assert [dataset[i].label for i in range(len(dataset))] == [label for label, _ in rows]
        for i, (_, row) in enumerate(rows):
            assert np.array_equal(dataset[i].image, pixels(split, row))


def test_prepare_reports_and_records_kept_and_dropped_counts(tmp_path: Path) -> None:
    reports = prepare(write_raw(tmp_path / "raw"), tmp_path / "out")
    assert [(r.split, r.usage, r.rows) for r in reports] == [
        ("train", "Training", 4),
        ("valid", "PublicTest", 2),
        ("test", "PrivateTest", 2),
    ]
    manifest = json.loads((tmp_path / "out/manifest.json").read_text(encoding="utf-8"))
    train = manifest["splits"]["train"]
    assert train["kept"] == 2
    assert train["kept_per_class"] == {
        "angry": 0, "disgust": 0, "fear": 0, "happy": 1, "sad": 0, "surprise": 0, "neutral": 1
    }  # fmt: skip
    assert train["dropped"] == {"no-majority": 1, "contempt": 0, "unknown": 0, "not-a-face": 1}
    assert manifest["splits"]["valid"]["dropped"]["contempt"] == 1
    assert manifest["splits"]["test"]["dropped"]["unknown"] == 1
    assert train["agreement"] == 1.0


def test_prepare_refuses_a_mirror_that_does_not_line_up_and_writes_nothing(tmp_path: Path) -> None:
    rows = dict(ROWS)
    rows["valid"] = [(3, ROWS["valid"][0][1]), ROWS["valid"][1]]  # original says happy, FER+ angry
    with pytest.raises(DatasetError, match="split valid"):
        prepare(write_raw(tmp_path / "raw", rows), tmp_path / "out")
    assert not (tmp_path / "out").exists()


ANGRY_VOTES = ROWS["valid"][0][1]


def test_prepare_accepts_a_split_whose_labels_agree_on_exactly_half(tmp_path: Path) -> None:
    rows = {**ROWS, "valid": [(0, ANGRY_VOTES), (3, ANGRY_VOTES)]}  # 1 of 2 kept rows agree
    reports = prepare(write_raw(tmp_path / "raw", rows), tmp_path / "out")
    assert reports[1].agreement == 0.5


def test_prepare_refuses_a_split_whose_labels_agree_on_a_third(tmp_path: Path) -> None:
    rows = {**ROWS, "valid": [(0, ANGRY_VOTES), (3, ANGRY_VOTES), (3, ANGRY_VOTES)]}
    with pytest.raises(DatasetError, match=r"agree on 0\.33 < 0\.5"):
        prepare(write_raw(tmp_path / "raw", rows), tmp_path / "out")


def test_prepare_refuses_a_split_whose_row_count_differs_from_fer_plus(tmp_path: Path) -> None:
    raw = write_raw(tmp_path / "raw")
    write_parquet(raw / "fer2013-hf/test.parquet", [1], [pixels("test", 0)])
    with pytest.raises(DatasetError, match="split test"):
        prepare(raw, tmp_path / "out")


@pytest.mark.parametrize("missing", ["fer2013-hf/train.parquet", "ferplus/fer2013new.csv"])
def test_prepare_fails_clearly_when_a_source_file_is_missing(tmp_path: Path, missing: str) -> None:
    raw = write_raw(tmp_path / "raw")
    (raw / missing).unlink()
    with pytest.raises(DatasetError):
        prepare(raw, tmp_path / "out")


# --- fetch ------------------------------------------------------------------------------------------


def local(url: str) -> BinaryIO:
    return Path(url).open("rb")


def pinned(tmp_path: Path, content: bytes, sha256: str | None = None) -> PinnedFile:
    source = tmp_path / "remote.bin"
    source.write_bytes(content)
    return PinnedFile("sub/file.bin", str(source), sha256 or hashlib.sha256(content).hexdigest())


def refuse(url: str) -> BinaryIO:
    msg = f"unexpected download of {url}"
    raise AssertionError(msg)


def test_fetch_downloads_a_file_whose_hash_matches(tmp_path: Path) -> None:
    fetch(tmp_path / "raw", [pinned(tmp_path, b"pixels")], local)
    assert (tmp_path / "raw/sub/file.bin").read_bytes() == b"pixels"
    assert not list((tmp_path / "raw/sub").glob("*.part"))


def test_fetch_deletes_a_download_whose_hash_differs_and_names_it(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match=r"sub/file\.bin"):
        fetch(tmp_path / "raw", [pinned(tmp_path, b"pixels", "0" * 64)], local)
    assert not list((tmp_path / "raw/sub").iterdir())


def test_fetch_skips_a_file_already_present_with_the_right_hash(tmp_path: Path) -> None:
    file = pinned(tmp_path, b"pixels")
    (tmp_path / "raw/sub").mkdir(parents=True)
    (tmp_path / "raw/sub/file.bin").write_bytes(b"pixels")
    fetch(tmp_path / "raw", [file], refuse)


def test_fetch_replaces_a_present_file_with_the_wrong_hash(tmp_path: Path) -> None:
    (tmp_path / "raw/sub").mkdir(parents=True)
    (tmp_path / "raw/sub/file.bin").write_bytes(b"stale")
    fetch(tmp_path / "raw", [pinned(tmp_path, b"pixels")], local)
    assert (tmp_path / "raw/sub/file.bin").read_bytes() == b"pixels"


def test_fetch_reports_a_failed_download_and_leaves_no_partial_file(tmp_path: Path) -> None:
    file = PinnedFile("sub/file.bin", str(tmp_path / "missing.bin"), "0" * 64)
    with pytest.raises(DatasetError, match="cannot download"):
        fetch(tmp_path / "raw", [file], local)
    assert not list((tmp_path / "raw/sub").iterdir())


def test_fetch_refuses_a_source_that_is_not_https(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="non-https"):
        fetch(tmp_path / "raw", [PinnedFile("f", "file:///etc/hosts", "0" * 64)])
