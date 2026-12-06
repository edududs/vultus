from vultus.shared.domain import Frame, PersonObservation, SceneAnalysis
from vultus.tracking.application.ports import PersonDetector, Tracker


def empty_analysis(frame: Frame) -> SceneAnalysis:
    """Sees nobody: the analysis until person detection arrives (M2)."""
    return SceneAnalysis(frame.index, frame.timestamp, ())


class PersonAnalysis:
    """Sees people: each frame is detected, then tracked; every track becomes one person without a face yet
    (RUN-03)."""

    def __init__(self, detector: PersonDetector, tracker: Tracker) -> None:
        self._detector = detector
        self._tracker = tracker

    def __call__(self, frame: Frame) -> SceneAnalysis:
        tracks = self._tracker.update(self._detector.detect(frame), frame.timestamp)
        people = tuple(PersonObservation(track.track_id, track.box, None) for track in tracks)
        return SceneAnalysis(frame.index, frame.timestamp, people)
