"""MOD-02, MOD-04, MOD-06 mechanism: verified, atomic downloads that leave nothing behind on failure."""

import hashlib
import zipfile
from pathlib import Path
from typing import BinaryIO, Self

import pytest

from vultus.shared.adapters.download import download_verified
from vultus.shared.domain import ModelDownloadError

MEMBER = "20230928/model/end2end.onnx"


def local(url: str) -> BinaryIO:
    return Path(url).open("rb")


def sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def remote(tmp_path: Path, content: bytes) -> str:
    source = tmp_path / "remote" / "file.bin"
    source.parent.mkdir(exist_ok=True)
    source.write_bytes(content)
    return str(source)


def remote_zip(tmp_path: Path, members: dict[str, bytes]) -> str:
    source = tmp_path / "remote" / "bundle.zip"
    source.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(source, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return str(source)


def listing(directory: Path) -> list[str]:
    return sorted(path.name for path in directory.iterdir())


def test_a_matching_download_is_the_only_file_left(tmp_path: Path) -> None:
    target = tmp_path / "models" / "m" / "m.onnx"

    download_verified(remote(tmp_path, b"weights"), sha(b"weights"), target, opener=local)

    assert target.read_bytes() == b"weights"
    assert listing(target.parent) == ["m.onnx"]


def test_a_hash_mismatch_names_both_hashes_and_leaves_nothing(tmp_path: Path) -> None:
    target = tmp_path / "m" / "m.onnx"
    expected = "0" * 64

    with pytest.raises(ModelDownloadError) as caught:
        download_verified(remote(tmp_path, b"weights"), expected, target, opener=local)

    assert expected in str(caught.value)
    assert sha(b"weights") in str(caught.value)
    assert listing(target.parent) == []


def test_a_failed_download_keeps_the_file_already_there(tmp_path: Path) -> None:
    target = tmp_path / "m" / "m.onnx"
    target.parent.mkdir()
    target.write_bytes(b"old")

    with pytest.raises(ModelDownloadError):
        download_verified(remote(tmp_path, b"weights"), "0" * 64, target, opener=local)

    assert target.read_bytes() == b"old"
    assert listing(target.parent) == ["m.onnx"]


def test_a_network_error_is_reported_and_leaves_nothing(tmp_path: Path) -> None:
    target = tmp_path / "m" / "m.onnx"

    with pytest.raises(ModelDownloadError, match="cannot download"):
        download_verified(str(tmp_path / "absent.bin"), "0" * 64, target, opener=local)

    assert listing(target.parent) == []


def test_an_interrupted_download_leaves_nothing(tmp_path: Path) -> None:
    class Interrupted:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def read(self, _size: int, /) -> bytes:
            raise KeyboardInterrupt

    target = tmp_path / "m" / "m.onnx"

    with pytest.raises(KeyboardInterrupt):
        download_verified("https://example.org/m.onnx", "0" * 64, target, opener=lambda _: Interrupted())

    assert listing(target.parent) == []


def test_only_https_sources_are_fetched_by_default(tmp_path: Path) -> None:
    with pytest.raises(ModelDownloadError, match="non-https"):
        download_verified(remote(tmp_path, b"weights"), sha(b"weights"), tmp_path / "m" / "m.onnx")


def test_an_archive_member_is_extracted_alone_and_the_archive_removed(tmp_path: Path) -> None:
    url = remote_zip(tmp_path, {MEMBER: b"weights", "20230928/model/readme.json": b"{}"})
    target = tmp_path / "m" / "m.onnx"

    download_verified(url, sha(b"weights"), target, opener=local, member=MEMBER)

    assert target.read_bytes() == b"weights"
    assert listing(target.parent) == ["m.onnx"]


def test_the_member_hash_is_verified_not_the_archive_hash(tmp_path: Path) -> None:
    url = remote_zip(tmp_path, {MEMBER: b"weights"})
    archive_hash = sha(Path(url).read_bytes())
    target = tmp_path / "m" / "m.onnx"

    with pytest.raises(ModelDownloadError):
        download_verified(url, archive_hash, target, opener=local, member=MEMBER)

    assert listing(target.parent) == []


def test_a_missing_member_is_named_and_leaves_nothing(tmp_path: Path) -> None:
    url = remote_zip(tmp_path, {"other.onnx": b"weights"})
    target = tmp_path / "m" / "m.onnx"

    with pytest.raises(ModelDownloadError, match=MEMBER):
        download_verified(url, sha(b"weights"), target, opener=local, member=MEMBER)

    assert listing(target.parent) == []


def test_a_download_that_is_not_an_archive_leaves_nothing(tmp_path: Path) -> None:
    target = tmp_path / "m" / "m.onnx"

    with pytest.raises(ModelDownloadError, match="not a zip"):
        download_verified(remote(tmp_path, b"weights"), sha(b"weights"), target, opener=local, member=MEMBER)

    assert listing(target.parent) == []
