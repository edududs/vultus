"""The guided take: which phase a moment falls in (COL-02) and which faces are worth keeping (COL-04)."""

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

from vultus.shared.domain import Expression, InvalidValueError

from .collection import PlanSettings, SamplerSettings

THUMBNAIL_SIDE = 16
_BT601 = np.array([0.114, 0.587, 0.299], dtype=np.float32)
"""Luma weights for B, G, R (BT.601), as `cv2.COLOR_BGR2GRAY` uses them."""
_COLOUR = 3


CUE_HINTS: dict[Expression, str] = {
    Expression.ANGRY: "brows down and together, lips pressed",
    Expression.DISGUST: "nose wrinkled, upper lip raised",
    Expression.FEAR: "eyes wide, brows up and together, lips stretched",
    Expression.HAPPY: "smile, cheeks raised",
    Expression.SAD: "lip corners down, inner brows up",
    Expression.SURPRISE: "brows up, eyes wide, mouth open",
    Expression.NEUTRAL: "relaxed face, no expression",
}
"""How to make each face, shown during its cue (COL-08)."""
MOVE = "move your head a little"


def capture_hint(expression: Expression) -> str:
    """What to do while an expression is captured (COL-08): neutral is a relaxed face, the others go from
    subtle to strong."""
    how = "relaxed face" if expression is Expression.NEUTRAL else "start subtle, end strong"
    return f"{how} - {MOVE}"


class PhaseKind(StrEnum):
    GET_READY = "get ready"
    CUE = "cue"
    CAPTURE = "capture"
    DONE = "done"


@dataclass(frozen=True, slots=True)
class Phase:
    """A stretch of the take `[started, ends)` in seconds since it began; `expression` is `None` before the
    first cue and once the take is done."""

    kind: PhaseKind
    expression: Expression | None
    started: float
    ends: float

    def left(self, elapsed: float) -> float:
        """Seconds until the phase ends (0 once done)."""
        return 0.0 if math.isinf(self.ends) else max(0.0, self.ends - elapsed)


class CollectPlan:
    """The phases of one take, laid out from `PlanSettings`; a moment exactly at a phase's end belongs to
    the next phase."""

    def __init__(self, settings: PlanSettings) -> None:
        self._settings = settings
        phases = [Phase(PhaseKind.GET_READY, None, 0.0, settings.start_delay)]
        at = settings.start_delay
        for expression in settings.expressions:
            phases.append(Phase(PhaseKind.CUE, expression, at, at + settings.cue_seconds))
            at += settings.cue_seconds
            phases.append(Phase(PhaseKind.CAPTURE, expression, at, at + settings.capture_seconds))
            at += settings.capture_seconds
        self._phases = tuple(phase for phase in phases if phase.ends > phase.started)
        self._total = at

    @property
    def settings(self) -> PlanSettings:
        return self._settings

    @property
    def total(self) -> float:
        return self._total

    def phase_at(self, elapsed: float) -> Phase:
        if not math.isfinite(elapsed) or elapsed < 0:
            msg = f"elapsed must be finite and >= 0, got {elapsed}"
            raise InvalidValueError(msg)
        for phase in self._phases:
            if phase.started <= elapsed < phase.ends:
                return phase
        return Phase(PhaseKind.DONE, None, self._total, math.inf)


def luma(image: NDArray[np.uint8]) -> NDArray[np.float32]:
    """BT.601 grey of a BGR (`H x W x 3`) or already grey (`H x W`) image, float32."""
    if image.ndim == _COLOUR - 1:
        return image.astype(np.float32)
    if image.ndim != _COLOUR or image.shape[2] != _COLOUR:
        msg = f"image must be H x W or H x W x 3, got shape {image.shape}"
        raise InvalidValueError(msg)
    return image.astype(np.float32) @ _BT601


def thumbnail(grey: NDArray[np.float32], side: int = THUMBNAIL_SIDE) -> NDArray[np.float32]:
    """`side x side` block means of `grey` (each output cell averages its share of the rows and columns,
    at least one of each), for any image of at least one pixel."""
    height, width = grey.shape
    if height < 1 or width < 1 or side < 1:
        msg = f"thumbnail needs a non-empty image and side >= 1, got {grey.shape} and {side}"
        raise InvalidValueError(msg)
    sums = np.zeros((height + 1, width + 1), dtype=np.float64)
    sums[1:, 1:] = grey.astype(np.float64).cumsum(axis=0).cumsum(axis=1)
    r0, r1 = _edges(height, side)
    c0, c1 = _edges(width, side)
    total = sums[np.ix_(r1, c1)] - sums[np.ix_(r0, c1)] - sums[np.ix_(r1, c0)] + sums[np.ix_(r0, c0)]
    area = np.outer(r1 - r0, c1 - c0)
    return (total / area).astype(np.float32)


def _edges(length: int, side: int) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    cells = np.arange(side)
    start = cells * length // side
    end = np.maximum((cells + 1) * length // side, start + 1)
    return start.astype(np.intp), np.minimum(end, length).astype(np.intp)


class SparseSampler:
    """Keeps the first face offered, then only faces at least `min_interval` seconds after the last kept
    one whose thumbnail differs from its by a mean absolute `min_change` grey levels or more."""

    def __init__(self, settings: SamplerSettings) -> None:
        self._settings = settings
        self._last: tuple[float, NDArray[np.float32]] | None = None

    @property
    def settings(self) -> SamplerSettings:
        return self._settings

    def offer(self, seconds: float, thumb: NDArray[np.float32]) -> bool:
        if self._last is not None:
            last_seconds, last_thumb = self._last
            if thumb.shape != last_thumb.shape:
                msg = f"thumbnail shape changed from {last_thumb.shape} to {thumb.shape}"
                raise InvalidValueError(msg)
            change = float(np.abs(thumb.astype(np.float64) - last_thumb).mean())
            if seconds - last_seconds < self._settings.min_interval or change < self._settings.min_change:
                return False
        self._last = (seconds, thumb)
        return True
