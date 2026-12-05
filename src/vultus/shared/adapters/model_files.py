"""Pretrained models under a models directory: `<models_dir>/<name>/<filename>` (FR-10, AD-002).

`require_model` is how every adapter opens its model: a missing file raises `MissingModelError` (callers warn
and skip the stage), a file that is not the pinned one raises `CorruptModelError` (callers stop, exit 1).
"""

from pathlib import Path

from vultus.shared.domain import (
    AssetStatus,
    CorruptModelError,
    MissingModelError,
    ModelAsset,
    pull_hint,
)

from .download import Opener, download_verified, https_opener
from .files import sha256_of

DEFAULT_MODELS_DIR = Path("models")


def status_of(asset: ModelAsset, models_dir: Path) -> AssetStatus:
    path = asset.path_in(models_dir)
    if not path.is_file():
        return AssetStatus.MISSING
    return AssetStatus.PRESENT if sha256_of(path) == asset.sha256 else AssetStatus.CORRUPT


def require_model(asset: ModelAsset, models_dir: Path) -> Path:
    """The path of `asset`, verified against its pinned SHA-256 (MOD-09)."""
    path = asset.path_in(models_dir)
    match status_of(asset, models_dir):
        case AssetStatus.MISSING:
            msg = f"model {asset.name} is not at {path}; {pull_hint(asset.name)}"
            raise MissingModelError(msg)
        case AssetStatus.CORRUPT:
            msg = f"model {asset.name} at {path} is not the pinned file; {pull_hint(asset.name)}"
            raise CorruptModelError(msg)
        case AssetStatus.PRESENT:
            return path


class HttpsModelFiles:
    """`ModelFiles` over a local directory, fetching pinned assets over https."""

    def __init__(self, models_dir: Path = DEFAULT_MODELS_DIR, opener: Opener = https_opener) -> None:
        self._models_dir = models_dir
        self._opener = opener

    def status(self, asset: ModelAsset) -> AssetStatus:
        return status_of(asset, self._models_dir)

    def fetch(self, asset: ModelAsset) -> None:
        download_verified(
            asset.url,
            asset.sha256,
            asset.path_in(self._models_dir),
            opener=self._opener,
            member=asset.archive_member,
        )
