from collections.abc import Sequence

from .detection import Detection, Track


def provisional_tracks(detections: Sequence[Detection]) -> tuple[Track, ...]:
    """PROVISIONAL, deleted by M3 (ByteTrack): numbers this frame's people `1..n` from left to right by box
    centre (top to bottom on ties), keeping each box and score (TRK-01).

    It knowingly breaks the `Tracker` port's promise that an ID is never reused: every frame starts again
    at 1, so an ID only means "n-th person from the left". Enough to draw people until M3 tracks them.
    """
    ordered = sorted(detections, key=lambda detection: (detection.box.center[0], detection.box.center[1]))
    return tuple(Track(number, d.box, d.score) for number, d in enumerate(ordered, start=1))
