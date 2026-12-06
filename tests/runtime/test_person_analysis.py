"""RUN-03: each frame analysed as detect -> track -> one person per track, no face yet."""

import numpy as np

from tests.fakes import RecordingTracker, ScriptedPersonDetector
from vultus.runtime.application.analysis import PersonAnalysis
from vultus.shared.domain import BoundingBox, Frame, PersonObservation
from vultus.tracking.adapters.provisional import PerFrameTracker
from vultus.tracking.domain import Detection

RIGHT = BoundingBox(400, 10, 500, 300)
LEFT = BoundingBox(20, 30, 120, 330)


def frame(index: int, timestamp: float) -> Frame:
    return Frame(index, timestamp, np.zeros((480, 640, 3), np.uint8))


def test_every_detected_person_is_one_observation_with_the_trackers_id_and_box() -> None:
    detector = ScriptedPersonDetector({7: [Detection(RIGHT, 0.9), Detection(LEFT, 0.8)]})
    analyze = PersonAnalysis(detector, PerFrameTracker())

    scene = analyze(frame(7, 0.25))

    assert (scene.frame_index, scene.timestamp) == (7, 0.25)
    assert set(scene.people) == {PersonObservation(1, LEFT, None), PersonObservation(2, RIGHT, None)}


def test_a_frame_without_people_has_none() -> None:
    analyze = PersonAnalysis(ScriptedPersonDetector({}), PerFrameTracker())

    assert analyze(frame(0, 0.0)).people == ()


def test_the_tracker_is_advanced_to_each_frames_timestamp() -> None:
    tracker = RecordingTracker()
    analyze = PersonAnalysis(ScriptedPersonDetector({}), tracker)

    for index, timestamp in enumerate([0.0, 0.04, 0.07]):
        analyze(frame(index, timestamp))

    assert tracker.timestamps == [0.0, 0.04, 0.07]
