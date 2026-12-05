"""MOD-01, MOD-03, MOD-04, MOD-09: models on disk, fetched from a local stand-in for the https source."""

import hashlib
import zipfile
from pathlib import Path
from typing import BinaryIO

import pytest

from vultus.shared.adapters.download import Opener
from vultus.shared.adapters.model_files import HttpsModelFiles, require_model, status_of
from vultus.shared.domain import AssetStatus, CorruptModelError, MissingModelError, ModelAsset

WEIGHTS = b"onnx weights"
MEMBER = "bundle/end2end.onnx"
URL = "https://example.org/bundle.zip"


def served(sources: dict[str, Path]) -> Opener:
    def open_(url: str) -> BinaryIO:
        return sources[url].open("rb")

    return open_


def zipped(tmp_path: Path) -> Path:
    archive = tmp_path / "remote.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr(MEMBER, WEIGHTS)
        bundle.writestr("bundle/detail.json", b"{}")
    return archive


ZIPPED = ModelAsset(
    "detector", URL, hashlib.sha256(WEIGHTS).hexdigest(), "detector.onnx", "Apache-2.0", archive_member=MEMBER
)


def test_a_zipped_model_goes_from_missing_to_present_at_its_path(tmp_path: Path) -> None:
    models = tmp_path / "models"
    files = HttpsModelFiles(models, served({URL: zipped(tmp_path)}))
    assert files.status(ZIPPED) is AssetStatus.MISSING

    files.fetch(ZIPPED)

    assert files.status(ZIPPED) is AssetStatus.PRESENT
    assert (models / "detector" / "detector.onnx").read_bytes() == WEIGHTS
    assert sorted(p.name for p in (models / "detector").iterdir()) == ["detector.onnx"]


def test_a_plain_model_is_stored_as_downloaded(tmp_path: Path) -> None:
    remote = tmp_path / "remote.onnx"
    remote.write_bytes(WEIGHTS)
    plain = ModelAsset("plain", "https://example.org/p.onnx", ZIPPED.sha256, "p.onnx", "MIT")
    files = HttpsModelFiles(tmp_path / "models", served({plain.url: remote}))

    files.fetch(plain)

    assert (tmp_path / "models" / "plain" / "p.onnx").read_bytes() == WEIGHTS


def test_a_corrupt_model_is_reported_then_replaced(tmp_path: Path) -> None:
    models = tmp_path / "models"
    path = ZIPPED.path_in(models)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"truncated")
    files = HttpsModelFiles(models, served({URL: zipped(tmp_path)}))
    assert files.status(ZIPPED) is AssetStatus.CORRUPT

    files.fetch(ZIPPED)

    assert path.read_bytes() == WEIGHTS
    assert status_of(ZIPPED, models) is AssetStatus.PRESENT


def test_require_model_returns_the_path_of_a_present_model(tmp_path: Path) -> None:
    path = ZIPPED.path_in(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(WEIGHTS)

    assert require_model(ZIPPED, tmp_path) == path


def test_require_model_on_a_missing_model_ends_with_the_pull_hint(tmp_path: Path) -> None:
    with pytest.raises(MissingModelError) as caught:
        require_model(ZIPPED, tmp_path)

    assert str(caught.value).endswith("run: vlts models pull detector")


def test_require_model_on_a_corrupt_model_is_a_distinct_error_with_the_hint(tmp_path: Path) -> None:
    path = ZIPPED.path_in(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"truncated")

    with pytest.raises(CorruptModelError) as caught:
        require_model(ZIPPED, tmp_path)

    assert str(caught.value).endswith("run: vlts models pull detector")
