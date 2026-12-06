"""COL-01: the cue's text and the mirrored preview's geometry."""

import pytest

from vultus.output.domain import Cue, cue_lines, mirror_box
from vultus.shared.domain import BoundingBox, InvalidValueError


def make(**changes: object) -> Cue:
    values: dict[str, object] = {
        "phase": "capture",
        "title": "SAD",
        "hint": "lip corners down, inner brows up",
        "seconds_left": 7.5,
        "progress": 0.25,
        "kept": 12,
        "step": (4, 7),
    }
    values.update(changes)
    return Cue(**values)  # pyright: ignore[reportArgumentType] - test builder over typed fields


def test_cue_lines() -> None:
    assert cue_lines(make()) == (
        "SAD",
        "lip corners down, inner brows up",
        "capture 4/7 - 7.5 s left - 12 kept",
    )
    ready = make(phase="get ready", title="get ready", step=(0, 7), kept=0, seconds_left=4.04)
    assert cue_lines(ready)[2] == "get ready - 4.0 s left - 0 kept"


@pytest.mark.parametrize(
    "changes",
    [
        {"seconds_left": -0.1},
        {"progress": 1.01},
        {"kept": -1},
        {"step": (8, 7)},
        {"seconds_left": float("inf")},
    ],
)
def test_impossible_cues_are_refused(changes: dict[str, object]) -> None:
    with pytest.raises(InvalidValueError):
        make(**changes)


def test_a_box_in_the_mirrored_preview() -> None:
    assert mirror_box(BoundingBox(10, 5, 30, 25), 100) == BoundingBox(70, 5, 90, 25)
