"""A pretrained model file pinned by URL and SHA-256 (FR-10, NFR-07)."""

import re
from dataclasses import dataclass
from pathlib import Path

from .errors import InvalidValueError

_NAME = re.compile(r"[a-z0-9][a-z0-9-]*")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_FILENAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_MEMBER = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]*(/[A-Za-z0-9_-][A-Za-z0-9._-]*)*")
"""A relative POSIX path inside an archive: no `.`/`..` segment, no backslash, drive or leading `/`."""


def pull_hint(name: str) -> str:
    """What the user runs to (re)fetch a model: the tail of every missing/corrupt-model message."""
    return f"run: vlts models pull {name}"


@dataclass(frozen=True, slots=True)
class ModelAsset:
    """One downloadable model file.

    ``name`` is the catalogue key (``vlts models pull <name>``); the file lands at
    ``<models_dir>/<name>/<filename>``. ``license`` is the SPDX-style id shown to the user. When
    ``archive_member`` is set, ``url`` is a zip archive and that member is the file stored. ``sha256``
    always pins the stored file, never the archive.
    """

    name: str
    url: str
    sha256: str
    filename: str
    license: str
    archive_member: str | None = None

    def __post_init__(self) -> None:
        if not _NAME.fullmatch(self.name):
            msg = f"model name must be lowercase kebab-case, got {self.name!r}"
            raise InvalidValueError(msg)
        if not self.url.startswith("https://"):
            msg = f"model url must be https, got {self.url!r}"
            raise InvalidValueError(msg)
        if not _SHA256.fullmatch(self.sha256):
            msg = f"sha256 must be 64 lowercase hex chars, got {self.sha256!r}"
            raise InvalidValueError(msg)
        if not _FILENAME.fullmatch(self.filename) or ".." in self.filename:
            msg = f"filename must be a plain file name, got {self.filename!r}"
            raise InvalidValueError(msg)
        if not self.license.strip():
            msg = "license must not be empty"
            raise InvalidValueError(msg)
        if self.archive_member is not None and not _MEMBER.fullmatch(self.archive_member):
            msg = f"archive_member must be a relative path inside the archive, got {self.archive_member!r}"
            raise InvalidValueError(msg)

    def path_in(self, models_dir: Path) -> Path:
        """Where this asset lives under ``models_dir``."""
        return models_dir / self.name / self.filename
