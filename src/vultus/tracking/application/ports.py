from collections.abc import Sequence
from typing import Protocol

from vultus.shared.domain import Frame
from vultus.tracking.domain import Detection, Track


class PersonDetector(Protocol):
    """Finds the people in a frame."""

    def detect(self, frame: Frame) -> Sequence[Detection]:
        """Every person in `frame`, boxes clipped to the frame; empty when there is none."""
        ...


class Tracker(Protocol):
    """Follows people across frames so each keeps one ID."""

    def update(self, detections: Sequence[Detection], timestamp: float) -> Sequence[Track]:
        """Advance to `timestamp` (seconds, non-decreasing across calls) with this frame's detections.

        Returns the confirmed tracks after this step. A person keeps the same `track_id` while tracked;
        an ID is never reused by the same tracker.
        """
        ...
