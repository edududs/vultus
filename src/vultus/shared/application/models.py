"""`vlts models pull`: fetch the selected models; one failure never stops the rest (MOD-03, MOD-06)."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum

from vultus.shared.domain import AssetStatus, ModelAsset, ModelDownloadError

from .ports import ModelFiles


class PullAction(StrEnum):
    PRESENT = "present"
    DOWNLOADED = "downloaded"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class PullOutcome:
    asset: ModelAsset
    action: PullAction
    error: str | None = None
    """Why it failed; `None` unless `action` is `FAILED`."""


def pull_models(
    assets: Sequence[ModelAsset],
    files: ModelFiles,
    *,
    on_fetch: Callable[[ModelAsset], None] = lambda _: None,
) -> list[PullOutcome]:
    """Fetch each asset that is missing or corrupt; `on_fetch` is told just before each download."""
    outcomes: list[PullOutcome] = []
    for asset in assets:
        if files.status(asset) is AssetStatus.PRESENT:
            outcomes.append(PullOutcome(asset, PullAction.PRESENT))
            continue
        on_fetch(asset)
        try:
            files.fetch(asset)
        except ModelDownloadError as error:
            outcomes.append(PullOutcome(asset, PullAction.FAILED, str(error)))
        else:
            outcomes.append(PullOutcome(asset, PullAction.DOWNLOADED))
    return outcomes
