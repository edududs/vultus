"""XPR-01/06 on the real trained model (`VLTS_MODELS_DIR`, never committed): it opens on CUDA, honours its
card (also an aligned `/2` one, CRP-04), and reads the faces of a 720p frame within the latency budget."""

import dataclasses
import json
import logging
import shutil
import statistics
import time
from pathlib import Path

import numpy as np
import pytest

from tests.face.real_models import MODELS_DIR
from vultus.face.adapters.crop import FacePixels
from vultus.face.adapters.expression import card_path, open_expression_classifier, read_model_card
from vultus.face.adapters.models import DEFAULT_EXPRESSION_MODEL
from vultus.face.domain import ExpressionPrediction, Face
from vultus.shared.domain import BoundingBox, Frame

pytestmark = pytest.mark.heavy

BUDGET_MS = 5.0
"""Median cost of reading 3 faces, preprocessing included (spec goal)."""
ALIGNED_CROP_MS = 0.5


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


def test_the_real_model_honours_an_aligned_v2_card_and_aligning_is_cheap(tmp_path: Path) -> None:
    """CRP-04 on the real model: its card rewritten to `/2` with eye-line alignment opens and classifies; the
    aligned crop of a 720p face costs at most half a millisecond (design risk: hot-path warp)."""
    model = MODELS_DIR / DEFAULT_EXPRESSION_MODEL
    if not model.is_file():
        pytest.skip(f"no trained model at {model}; run: vlts train (or set VLTS_MODELS_DIR)")
    copy = tmp_path / model.name  # a scratch copy outside the repository, deleted with tmp_path
    shutil.copyfile(model, copy)
    card = read_model_card(model)
    aligned = dataclasses.replace(card, crop=dataclasses.replace(card.crop, aligned=True))
    card_path(copy).write_text(json.dumps(aligned.to_json_dict()), encoding="utf-8")
    frame = Frame(0, 0.0, np.random.default_rng(1).integers(0, 256, (720, 1280, 3), dtype=np.uint8))
    box = BoundingBox(560, 260, 680, 410)
    tilted = np.array([[595, 310], [645, 325], [620, 345], [600, 370], [640, 375]], dtype=np.float32)

    classifier = open_expression_classifier(copy)
    predictions = classifier.classify(frame, [Face(box, 0.9, tilted)])

    assert classifier.card.crop.aligned
    assert len(predictions) == 1
    pixels = FacePixels(aligned.crop, aligned.interface)
    for _ in range(50):
        pixels.crop(frame.image, box, tilted)
    timings: list[float] = []
    for _ in range(500):
        started = time.perf_counter()
        pixels.crop(frame.image, box, tilted)
        timings.append((time.perf_counter() - started) * 1000)
    median = statistics.median(timings)
    print(f"aligned face crop: median {median:.3f} ms")  # noqa: T201
    assert median <= ALIGNED_CROP_MS
