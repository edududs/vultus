"""What the guided-collection window shows (COL-01), as text and geometry; drawing is the adapter's job."""

import math
from dataclasses import dataclass

from vultus.shared.domain import BoundingBox, InvalidValueError, is_unit_interval


@dataclass(frozen=True, slots=True)
class Cue:
    """The state of a guided take at one frame. `step` is `(i, n)`: expression `i` of `n` (0 before the
    first); `face` is the face being tracked, `kept_now` whether it was just stored."""

    phase: str
    title: str
    hint: str
    seconds_left: float
    progress: float
    kept: int
    step: tuple[int, int]
    face: BoundingBox | None = None
    kept_now: bool = False

    def __post_init__(self) -> None:
        if not (math.isfinite(self.seconds_left) and self.seconds_left >= 0):
            msg = f"seconds_left must be finite and >= 0, got {self.seconds_left}"
            raise InvalidValueError(msg)
        if not is_unit_interval(self.progress):
            msg = f"progress must be in [0, 1], got {self.progress}"
            raise InvalidValueError(msg)
        if self.kept < 0 or not 0 <= self.step[0] <= self.step[1]:
            msg = f"kept must be >= 0 and step within its count, got {self.kept} and {self.step}"
            raise InvalidValueError(msg)


def cue_lines(cue: Cue) -> tuple[str, str, str]:
    """Title, hint and status lines: e.g. `SAD`, `lip corners down, inner brows up`,
    `capture 4/7 - 7.5 s left - 12 kept`."""
    index, count = cue.step
    step = f" {index}/{count}" if index else ""
    status = f"{cue.phase}{step} - {cue.seconds_left:.1f} s left - {cue.kept} kept"
    return cue.title, cue.hint, status


def mirror_box(box: BoundingBox, width: int) -> BoundingBox:
    """`box` in a horizontally mirrored image of `width` pixels (the preview is mirrored, the data is not)."""
    return BoundingBox(width - box.x2, box.y1, width - box.x1, box.y2)
