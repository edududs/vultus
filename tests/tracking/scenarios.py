"""Synthetic detection sequences for the tracker scenarios: people as box paths, no images (AD-010)."""

from collections.abc import Mapping, Sequence

import numpy as np

from vultus.shared.domain import BoundingBox
from vultus.tracking.application.ports import Tracker
from vultus.tracking.domain import Detection

FPS = 30
FRAME = 1 / FPS

type Path = list[BoundingBox | None]
"""Where one person is detected at each step; `None` when they are not."""


def times(frames: Sequence[int]) -> list[float]:
    """The timestamps of these frame numbers at 30 FPS (a gap in `frames` is dropped frames)."""
    return [frame * FRAME for frame in frames]


def walking(start: BoundingBox, velocity: tuple[float, float], at: Sequence[float]) -> Path:
    """`start` moving at `velocity` pixels per second, at each timestamp of `at`."""
    vx, vy = velocity
    return [
        BoundingBox(start.x1 + vx * t, start.y1 + vy * t, start.x2 + vx * t, start.y2 + vy * t) for t in at
    ]


def jittered(box: BoundingBox, amplitude: float, steps: int, seed: int = 0) -> Path:
    """`box` with each corner moved by up to `amplitude` pixels, independently at each step."""
    rng = np.random.default_rng(seed)
    noise = rng.uniform(-amplitude, amplitude, (steps, 4))
    return [BoundingBox(box.x1 + a, box.y1 + b, box.x2 + c, box.y2 + d) for a, b, c, d in noise.tolist()]


def follow(
    tracker: Tracker, people: Mapping[str, Path], at: Sequence[float], score: float = 0.9
) -> dict[str, list[int | None]]:
    """Feeds the people's paths to `tracker`, one step per timestamp, and gives the ID each person was
    reported with at each step (`None` when not reported). A track is someone's when it carries their box."""
    reported: dict[str, list[int | None]] = {name: [] for name in people}
    for step, timestamp in enumerate(at):
        boxes = {name: path[step] for name, path in people.items()}
        detections = [Detection(box, score) for box in boxes.values() if box is not None]
        ids = {track.box: track.track_id for track in tracker.update(detections, timestamp)}
        for name, box in boxes.items():
            reported[name].append(None if box is None else ids.get(box))
    return reported
