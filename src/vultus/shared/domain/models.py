"""The catalogue of pretrained models Vultus can pull, and the state of each on disk (FR-10)."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from .errors import InvalidValueError, UnknownModelError
from .model_asset import ModelAsset


class AssetStatus(StrEnum):
    PRESENT = "present"
    """On disk with the pinned SHA-256."""
    MISSING = "missing"
    CORRUPT = "corrupt"
    """On disk with another SHA-256."""


@dataclass(frozen=True, slots=True)
class ModelCatalogue:
    """Every model Vultus knows, in display order; names are unique (MOD-10)."""

    assets: tuple[ModelAsset, ...]

    def __post_init__(self) -> None:
        names = [asset.name for asset in self.assets]
        if len(set(names)) != len(names):
            msg = f"model names must be unique, got {names}"
            raise InvalidValueError(msg)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(asset.name for asset in self.assets)

    def select(self, names: Sequence[str]) -> tuple[ModelAsset, ...]:
        """The assets named, in the order first named; all of them when `names` is empty (MOD-05)."""
        if not names:
            return self.assets
        unknown = [name for name in names if name not in self.names]
        if unknown:
            msg = f"unknown model {', '.join(unknown)}; known: {', '.join(self.names)}"
            raise UnknownModelError(msg)
        by_name = {asset.name: asset for asset in self.assets}
        return tuple(by_name[name] for name in dict.fromkeys(names))
