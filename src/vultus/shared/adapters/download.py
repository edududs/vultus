"""Pinned downloads: https only, SHA-256 verified, written atomically, nothing left behind on failure.

Shared by `vlts models pull` and `vlts dataset ferplus` (NFR-07). The temp files live beside the target, so
the final `os.replace` is an atomic rename on the same volume, and each run gets unique temp names.
"""

import os
import shutil
import tempfile
import zipfile
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Protocol
from urllib.error import URLError
from urllib.request import urlopen

from vultus.shared.domain import ModelDownloadError

from .files import sha256_of

_CHUNK = 1 << 20
TIMEOUT_SECONDS = 60


class Readable(Protocol):
    def read(self, size: int, /) -> bytes: ...


type Opener = Callable[[str], AbstractContextManager[Readable]]


def https_opener(url: str) -> AbstractContextManager[Readable]:
    if not url.startswith("https://"):
        msg = f"refusing a non-https source: {url}"
        raise ModelDownloadError(msg)
    return urlopen(url, timeout=TIMEOUT_SECONDS)  # noqa: S310 - scheme checked just above


def download_verified(
    url: str, sha256: str, target: Path, *, opener: Opener = https_opener, member: str | None = None
) -> None:
    """Put the file at `url` (or the `member` of the zip archive at `url`) at `target` if its SHA-256 is
    `sha256`. Any failure raises `ModelDownloadError`, leaves `target` as it was and removes every temp
    file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with _temp_beside(target) as part:
        try:
            if member is None:
                _fetch(url, part, opener)
            else:
                with _temp_beside(target) as archive:
                    _fetch(url, archive, opener)
                    _extract(archive, member, part)
        except (OSError, URLError) as error:
            msg = f"cannot download {url}: {error}"
            raise ModelDownloadError(msg) from error
        digest = sha256_of(part)
        if digest != sha256:
            what = f"{member} in {url}" if member else url
            msg = f"{what} has SHA-256 {digest}, expected {sha256}"
            raise ModelDownloadError(msg)
        part.replace(target)


@contextmanager
def _temp_beside(target: Path) -> Generator[Path]:
    handle, name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".part")
    os.close(handle)
    path = Path(name)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def _fetch(url: str, destination: Path, opener: Opener) -> None:
    with opener(url) as response, destination.open("wb") as out:
        while chunk := response.read(_CHUNK):
            out.write(chunk)


def _extract(archive: Path, member: str, destination: Path) -> None:
    try:
        with zipfile.ZipFile(archive) as bundle, bundle.open(member) as source, destination.open("wb") as out:
            shutil.copyfileobj(source, out, _CHUNK)
    except zipfile.BadZipFile as error:
        msg = f"the download is not a zip archive: {error}"
        raise ModelDownloadError(msg) from error
    except KeyError as error:
        msg = f"the archive has no {member}"
        raise ModelDownloadError(msg) from error
