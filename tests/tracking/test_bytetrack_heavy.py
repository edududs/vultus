"""PERF-02 (wall clock) and RUN-09 (the real model) for the ByteTrack path of `vlts run`. Real models come
from `VLTS_MODELS_DIR` (or the repo's `models/`)."""

import statistics
import time

import pytest

from tests.face.real_models import MODELS_DIR, model_file
from tests.golden import golden_frame
from vultus.cli.run import person_analysis
from vultus.shared.domain import BoundingBox, Frame
from vultus.tracking.adapters.models import PERSON_DETECTOR
from vultus.tracking.domain import ByteTracker, Detection

pytestmark = pytest.mark.heavy

TRACKER_BUDGET_MS = 1.0
PEOPLE, WARM_UP, RUNS = 20, 20, 200


def crowd(step: int) -> list[Detection]:
    """20 people on a 5 x 4 grid of a 1280 x 720 frame, each walking 2 px a frame."""
    return [
        Detection(BoundingBox(x + 2 * step, y, x + 2 * step + 60, y + 150), 0.9)
        for x in range(20, 1200, 240)
        for y in range(10, 720, 180)
    ][:PEOPLE]


def test_a_tracker_step_with_twenty_people_fits_its_budget() -> None:
    """PERF-02: warm median of `update` with 20 detections against 20 live tracks."""
    tracker = ByteTracker()
    for step in range(WARM_UP):
        assert len(tracker.update(crowd(step), step / 30)) == PEOPLE

    timings: list[float] = []
    for step in range(WARM_UP, WARM_UP + RUNS):
        detections = crowd(step)
        start = time.perf_counter()
        tracks = tracker.update(detections, step / 30)
        timings.append((time.perf_counter() - start) * 1000)
        assert [track.track_id for track in tracks] == list(range(1, PEOPLE + 1))

    median = statistics.median(timings)
    print(f"PERF-02 ByteTracker.update, 20 people: median {median:.3f} ms over {RUNS} warm runs")  # noqa: T201 - the report
    assert median < TRACKER_BUDGET_MS, f"median {median:.3f} ms"


@pytest.mark.parametrize(("width", "height"), [(160, 120), (1280, 720)])
def test_the_real_detector_at_the_low_threshold_draws_nobody_on_synthetic_frames(
    width: int, height: int
) -> None:
    """RUN-09: low-score noise reaches the tracker but never the screen."""
    model_file(PERSON_DETECTOR)  # skips with the pull hint when it is not pulled
    analyze = person_analysis(detect=True, models_dir=MODELS_DIR)

    for index in range(10):
        scene = analyze(Frame(index, index / 30, golden_frame(index, width, height)))
        assert scene.people == (), index
