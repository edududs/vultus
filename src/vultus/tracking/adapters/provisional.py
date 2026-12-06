from collections.abc import Sequence

from vultus.tracking.domain import Detection, Track, provisional_tracks


class PerFrameTracker:
    """PROVISIONAL `Tracker` until ByteTrack (M3 deletes it): numbers each frame's people 1..n from the left.

    It breaks the port's "an ID is never reused" promise on purpose: IDs restart at 1 every frame. It stays
    out of the `Tracker` contract suite M3 writes.
    """

    def update(self, detections: Sequence[Detection], timestamp: float) -> tuple[Track, ...]:
        del timestamp  # nothing is followed over time
        return provisional_tracks(detections)
