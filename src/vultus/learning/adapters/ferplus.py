"""FER2013 images (HF mirror `AutumnQiu/fer2013`) labelled by Microsoft FER+ majority votes (AD-008).

`fetch` downloads the pinned files (URL at a fixed revision + SHA-256, NFR-07); `prepare` joins images and
votes row by row and writes model-shaped `train`/`valid`/`test` splits plus a manifest of counts. Nothing here
is redistributed: every user downloads from the original sources.
"""

import csv
import hashlib
import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast
from urllib.error import URLError
from urllib.request import urlopen

import cv2
import numpy as np
import pyarrow.parquet as pq

from vultus.learning.application.errors import DatasetError
from vultus.learning.domain import (
    FERPLUS_COLUMNS,
    MODEL_SIDE,
    DropReason,
    LabelledArrays,
    majority_label,
)
from vultus.shared.domain import Expression

from .npz_dataset import save_split

_HF = (
    "https://huggingface.co/datasets/AutumnQiu/fer2013/resolve/9c0267afc93fa4d4bfc05d7ff1108a04f72e8392/data"
)
_FERPLUS = "https://raw.githubusercontent.com/microsoft/FERPlus/ae2128abf776409c93e50cf7c9d87180673314e6"
_CHUNK = 1 << 20
MIN_AGREEMENT = 0.5
"""Original FER2013 labels agree with FER+ majorities on ~0.65 of aligned rows and ~0.18 of shuffled ones."""


@dataclass(frozen=True, slots=True)
class PinnedFile:
    relative: str
    url: str
    sha256: str


PINNED = (
    PinnedFile(
        "fer2013-hf/train.parquet",
        f"{_HF}/train-00000-of-00001.parquet",
        "f02d2f0013d424f087325ca802914b955f12d8a4bbb0d0b929defb2fecdf6f9b",
    ),
    PinnedFile(
        "fer2013-hf/valid.parquet",
        f"{_HF}/valid-00000-of-00001.parquet",
        "3577f5721214e41710069bfeb55768f8e0abe877499f7652c1fa085dcd80f110",
    ),
    PinnedFile(
        "fer2013-hf/test.parquet",
        f"{_HF}/test-00000-of-00001.parquet",
        "bed4a9621b660159a30305dace4042b7d602817939e2277d462c63de94f46c14",
    ),
    PinnedFile(
        "ferplus/fer2013new.csv",
        f"{_FERPLUS}/fer2013new.csv",
        "9206e20d62f56475939f516847d61753e4860caeac9718b560129541b776fc2c",
    ),
)
SPLITS = (("train", "Training"), ("valid", "PublicTest"), ("test", "PrivateTest"))
"""Our split name and the FER2013 `Usage` it is, in file order."""
_VOTES = "ferplus/fer2013new.csv"


class Readable(Protocol):
    def read(self, size: int, /) -> bytes: ...


type Opener = Callable[[str], AbstractContextManager[Readable]]


def _https(url: str) -> AbstractContextManager[Readable]:
    if not url.startswith("https://"):
        msg = f"refusing a non-https source: {url}"
        raise DatasetError(msg)
    return urlopen(url, timeout=60)  # noqa: S310 - scheme checked just above


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(raw_root: Path, files: Sequence[PinnedFile] = PINNED, opener: Opener = _https) -> None:
    """Download each pinned file unless it is already there with the right SHA-256 (DAT-01, DAT-02)."""
    for pinned in files:
        target = raw_root / pinned.relative
        if target.is_file() and sha256_of(target) == pinned.sha256:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f"{target.name}.part")
        try:
            with opener(pinned.url) as response, partial.open("wb") as out:
                while chunk := response.read(_CHUNK):
                    out.write(chunk)
        except (OSError, URLError) as error:
            partial.unlink(missing_ok=True)
            msg = f"cannot download {pinned.url}: {error}"
            raise DatasetError(msg) from error
        digest = sha256_of(partial)
        if digest != pinned.sha256:
            partial.unlink()
            msg = f"{pinned.relative} from {pinned.url} has SHA-256 {digest}, expected {pinned.sha256}"
            raise DatasetError(msg)
        partial.replace(target)


@dataclass(frozen=True, slots=True)
class SplitReport:
    """What preparing one split kept and dropped, and how well the two sources agree."""

    split: str
    usage: str
    rows: int
    agreement: float
    kept: Mapping[Expression, int]
    dropped: Mapping[DropReason, int]

    def to_json_dict(self) -> dict[str, object]:
        return {
            "usage": self.usage,
            "rows": self.rows,
            "kept": sum(self.kept.values()),
            "agreement": round(self.agreement, 4),
            "kept_per_class": {expression.value: self.kept.get(expression, 0) for expression in Expression},
            "dropped": {reason.value: self.dropped.get(reason, 0) for reason in DropReason},
        }


def prepare(raw_root: Path, out_root: Path) -> tuple[SplitReport, ...]:
    """Write `<out_root>/{train,valid,test}.npz` and `manifest.json`. Every split is checked against the
    FER+ rows before anything is written (DAT-03, DAT-04)."""
    votes = _votes_by_usage(raw_root / _VOTES)
    prepared = [
        _prepare_split(split, usage, raw_root / f"fer2013-hf/{split}.parquet", votes.get(usage, []))
        for split, usage in SPLITS
    ]
    for (split, _), (data, _) in zip(SPLITS, prepared, strict=True):
        save_split(out_root / f"{split}.npz", data)
    reports = tuple(report for _, report in prepared)
    manifest = {
        "sources": {pinned.relative: pinned.sha256 for pinned in PINNED},
        "label_rule": "FER+ majority (microsoft/FERPlus src/ferplus.py, mode 'majority')",
        "splits": {report.split: report.to_json_dict() for report in reports},
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return reports


def _votes_by_usage(path: Path) -> dict[str, list[list[int]]]:
    groups: dict[str, list[list[int]]] = {}
    try:
        with path.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                groups.setdefault(row["Usage"], []).append([int(row[column]) for column in FERPLUS_COLUMNS])
    except (OSError, KeyError, ValueError) as error:
        msg = f"cannot read FER+ votes from {path}: {error}"
        raise DatasetError(msg) from error
    return groups


def _prepare_split(
    split: str, usage: str, parquet: Path, votes: Sequence[Sequence[int]]
) -> tuple[LabelledArrays, SplitReport]:
    originals, encoded = _read_parquet(parquet)
    if len(originals) != len(votes):
        msg = f"split {split}: {len(originals)} images but FER+ has {len(votes)} {usage} rows"
        raise DatasetError(msg)
    order = list(Expression)
    outcomes = [majority_label(row) for row in votes]
    kept = [(i, order.index(o)) for i, o in enumerate(outcomes) if isinstance(o, Expression)]
    agreement = sum(originals[i] == label for i, label in kept) / len(kept) if kept else 0.0
    if agreement < MIN_AGREEMENT:
        msg = (
            f"split {split}: original and FER+ labels agree on {agreement:.2f} < {MIN_AGREEMENT} of rows;"
            " the image mirror does not line up with fer2013new.csv"
        )
        raise DatasetError(msg)
    images = np.empty((len(kept), MODEL_SIDE, MODEL_SIDE), dtype=np.uint8)
    for slot, (row, _) in enumerate(kept):
        images[slot] = _decode(encoded[row], split, row)
    labels = np.array([label for _, label in kept], dtype=np.int64)
    report = SplitReport(
        split=split,
        usage=usage,
        rows=len(votes),
        agreement=agreement,
        kept=Counter(o for o in outcomes if isinstance(o, Expression)),
        dropped=Counter(o for o in outcomes if isinstance(o, DropReason)),
    )
    return LabelledArrays(images, labels), report


def _read_parquet(path: Path) -> tuple[list[int], list[bytes]]:
    try:
        table = pq.read_table(path, columns=["label", "image"])  # pyright: ignore[reportUnknownMemberType] - stub leaves IO[...] unparametrised
    except OSError as error:
        msg = f"cannot read {path}: {error}"
        raise DatasetError(msg) from error
    labels = [int(cast("int", value)) for value in table.column("label").to_pylist()]
    images = [cast("dict[str, bytes]", cell)["bytes"] for cell in table.column("image").to_pylist()]
    return labels, images


def _decode(encoded: bytes, split: str, row: int) -> np.ndarray[tuple[int, int], np.dtype[np.uint8]]:
    image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None or image.shape != (MODEL_SIDE, MODEL_SIDE):
        msg = f"split {split} row {row}: not a {MODEL_SIDE}x{MODEL_SIDE} image"
        raise DatasetError(msg)
    return np.asarray(image, dtype=np.uint8).reshape(MODEL_SIDE, MODEL_SIDE)
