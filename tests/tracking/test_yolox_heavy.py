"""DET-04 and PERF-01 on the pulled model and the GPU. Needs `vlts models pull person-yolox-tiny`."""

import statistics
import time

import numpy as np
import pytest

from tests.face.real_models import MODELS_DIR, model_file
from tests.golden import golden_frame
from vultus.shared.domain import Frame
from vultus.tracking.adapters.models import PERSON_DETECTOR
from vultus.tracking.adapters.yolox import open_person_detector

pytestmark = pytest.mark.heavy

FRAME_BUDGET_MS = 33.0
WARM_UP, RUNS = 5, 50


def test_synthetic_golden_frames_hold_nobody() -> None:
    model_file(PERSON_DETECTOR)  # skips with the pull hint when it is not pulled
    detector = open_person_detector(MODELS_DIR)

    for index, (width, height) in enumerate([(160, 120), (1280, 720)]):
        assert detector.detect(Frame(index, 0.0, golden_frame(index, width, height))) == ()


def test_detecting_people_in_a_720p_frame_fits_the_frame_budget() -> None:
    """PERF-01: warm median of `detect` (letterbox + inference + decoding) on a 1280x720 frame."""
    model_file(PERSON_DETECTOR)  # skips with the pull hint when it is not pulled
    detector = open_person_detector(MODELS_DIR)
    frame = Frame(0, 0.0, np.random.default_rng(0).integers(0, 256, (720, 1280, 3), dtype=np.uint8))
    for _ in range(WARM_UP):
        detector.detect(frame)

    timings: list[float] = []
    for _ in range(RUNS):
        start = time.perf_counter()
        detector.detect(frame)
        timings.append((time.perf_counter() - start) * 1000)

    median = statistics.median(timings)
    print(f"PERF-01 detect 1280x720: median {median:.2f} ms over {RUNS} warm runs")  # noqa: T201 - the report
    assert median <= FRAME_BUDGET_MS, f"median {median:.2f} ms"
