from typing import Protocol

from vultus.shared.domain import AssetStatus, ModelAsset


class ModelFiles(Protocol):
    """Where pretrained models live on disk, and how a pinned one gets there."""

    def status(self, asset: ModelAsset) -> AssetStatus:
        """Whether `asset` is on disk with its pinned SHA-256. Never touches the network."""
        ...

    def fetch(self, asset: ModelAsset) -> None:
        """Download, verify and atomically store `asset`, replacing what is there.

        Raises `ModelDownloadError` and leaves the disk as it was when that fails.
        """
        ...
