"""XPR-01/06 on the real trained model (`VLTS_MODELS_DIR`, never committed): it opens on CUDA, honours its
card, and reads the faces of a 720p frame within the latency budget."""

import logging
import statistics
import time

import numpy as np
import pytest

from tests.face.real_models import MODELS_DIR
from vultus.face.adapters.expression import open_expression_classifier
from vultus.face.adapters.models import DEFAULT_EXPRESSION_MODEL
from vultus.face.domain import ExpressionPrediction, Face
from vultus.shared.domain import BoundingBox, Frame

pytestmark = pytest.mark.heavy

BUDGET_MS = 5.0
"""Median cost of reading 3 faces, preprocessing included (spec goal)."""


def faces() -> list[Face]:
    keypoints = np.zeros((5, 2), dtype=np.float32)
    return [Face(BoundingBox(200 + 300 * i, 200, 320 + 300 * i, 350), 0.9, keypoints) for i in range(3)]


def test_the_real_model_reads_three_faces_on_cuda_within_budget(caplog: pytest.LogCaptureFixture) -> None:
    model = MODELS_DIR / DEFAULT_EXPRESSION_MODEL
    if not model.is_file():
        pytest.skip(f"no trained model at {model}; run: vlts train (or set VLTS_MODELS_DIR)")
    frame = Frame(0, 0.0, np.random.default_rng(0).integers(0, 256, (720, 1280, 3), dtype=np.uint8))

    with caplog.at_level(logging.WARNING):
        classifier = open_expression_classifier(model)
    predictions = classifier.classify(frame, faces())
    for _ in range(20):
        classifier.classify(frame, faces())
    timings: list[float] = []
    for _ in range(200):
        started = time.perf_counter()
        classifier.classify(frame, faces())
        timings.append((time.perf_counter() - started) * 1000)

    median = statistics.median(timings)
    print(f"expression: 3 faces, median {median:.2f} ms, p95 {np.percentile(timings, 95):.2f} ms")  # noqa: T201
    assert caplog.records == []  # no "runs on the CPU" warning: the session got CUDA first (XPR-06)
    assert classifier.card.name == "ferplus-cnn"
    assert len(predictions) == 3
    assert all(isinstance(prediction, ExpressionPrediction) for prediction in predictions)
    assert median <= BUDGET_MS
