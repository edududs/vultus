"""CAL-01, CAL-02, CRD-01: per-class calibration and its place in the model card."""

import json
import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from vultus.learning.domain import (
    CLASS_COUNT,
    TEMPERATURES,
    Calibration,
    ConfusionMatrix,
    balanced_nll,
    fit_calibration,
    identity_calibration,
)
from vultus.shared.domain import InvalidValueError

NEUTRAL = 6


def probability_rows(rows: int) -> st.SearchStrategy[np.ndarray]:
    return arrays(np.float32, (rows, CLASS_COUNT), elements=st.floats(0, 1, width=32)).map(
        lambda raw: (raw + np.float32(1e-3)) / (raw + np.float32(1e-3)).sum(axis=1, keepdims=True)
    )


biases = arrays(np.float32, CLASS_COUNT, elements=st.floats(-5, 5, width=32))


@given(probability_rows(8))
def test_the_identity_returns_the_input(probabilities: np.ndarray) -> None:
    """CAL-01."""
    np.testing.assert_allclose(identity_calibration().apply(probabilities), probabilities, atol=1e-6)


@given(probability_rows(8), st.floats(0.1, 10), biases)
def test_calibrated_rows_are_probabilities(
    probabilities: np.ndarray, temperature: float, bias: np.ndarray
) -> None:
    out = Calibration(temperature, bias, "x", 1).apply(probabilities)
    assert out.dtype == np.float32
    assert out.shape == probabilities.shape
    assert bool((out >= 0).all())
    np.testing.assert_allclose(out.sum(axis=1), 1.0, atol=1e-5)


@given(probability_rows(8), st.floats(0.1, 10))
def test_temperature_alone_keeps_every_decision(probabilities: np.ndarray, temperature: float) -> None:
    out = Calibration(temperature, np.zeros(CLASS_COUNT, dtype=np.float32), "x", 1).apply(probabilities)
    distinct = np.sort(probabilities, axis=1)
    clear = distinct[:, -1] - distinct[:, -2] > 1e-4  # a near tie may flip by float error
    np.testing.assert_array_equal(out.argmax(axis=1)[clear], probabilities.argmax(axis=1)[clear])


def test_an_uneven_row_at_t2_with_a_bias_matches_the_formula_by_hand() -> None:
    """CAL-01: softmax(log p / T + b), here T = 2 and a non-zero b."""
    row = np.array([[0.5, 0.1, 0.05, 0.2, 0.05, 0.05, 0.05]], dtype=np.float32)
    bias = np.array([0.0, 0.3, 0.0, -0.2, 0.0, 0.1, -0.2], dtype=np.float32)
    logits = [math.log(p) / 2 + b for p, b in zip(row[0].tolist(), bias.tolist(), strict=True)]
    total = sum(math.exp(value) for value in logits)
    expected = [math.exp(value) / total for value in logits]
    np.testing.assert_allclose(Calibration(2.0, bias, "x", 1).apply(row)[0], expected, rtol=1e-5)
    assert expected[0] == pytest.approx(0.2974, abs=1e-4)  # the formula, worked out by hand once


def test_a_hard_zero_stays_finite() -> None:
    rows = np.array([[1, 0, 0, 0, 0, 0, 0]], dtype=np.float32)
    out = Calibration(2.0, np.zeros(CLASS_COUNT, dtype=np.float32), "x", 1).apply(rows)
    assert bool(np.isfinite(out).all())
    assert out[0, 0] > 0.99


def neutral_biased_set(seed: int = 0, per_class: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """A model that leans toward neutral: the true class gets 0.45, neutral 0.35 extra on top of noise."""
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(CLASS_COUNT), per_class).astype(np.int64)
    raw = rng.uniform(0.0, 0.3, (len(labels), CLASS_COUNT))
    raw[np.arange(len(labels)), labels] += rng.uniform(0.2, 0.7, len(labels))
    raw[:, NEUTRAL] += 0.45
    return (raw / raw.sum(axis=1, keepdims=True)).astype(np.float32), labels


def test_fitting_moves_decisions_away_from_an_over_predicted_class() -> None:
    """CAL-02: balanced accuracy rises and balanced NLL does not, against no calibration."""
    probabilities, labels = neutral_biased_set()
    calibration = fit_calibration(probabilities, labels, fitted_on="takes/validation")

    before = ConfusionMatrix.of(labels, probabilities.argmax(axis=1).astype(np.int64))
    after = ConfusionMatrix.of(labels, calibration.apply(probabilities).argmax(axis=1).astype(np.int64))
    assert after.balanced_accuracy > before.balanced_accuracy + 0.05
    assert balanced_nll(probabilities, labels, calibration) <= balanced_nll(
        probabilities, labels, identity_calibration()
    )
    assert calibration.bias[NEUTRAL] == calibration.bias.min()
    assert abs(float(calibration.bias.mean())) < 1e-5
    assert calibration.temperature in TEMPERATURES
    assert (calibration.fitted_on, calibration.samples) == ("takes/validation", len(labels))


def test_fitting_is_deterministic() -> None:
    probabilities, labels = neutral_biased_set(seed=3)
    first = fit_calibration(probabilities, labels, fitted_on="v")
    second = fit_calibration(probabilities.copy(), labels.copy(), fitted_on="v")
    assert first.temperature == second.temperature
    np.testing.assert_array_equal(first.bias, second.bias)


def test_an_absent_class_keeps_bias_zero() -> None:
    probabilities, labels = neutral_biased_set()
    present = labels != 1  # no disgust in the validation takes
    calibration = fit_calibration(probabilities[present], labels[present], fitted_on="v")
    assert calibration.bias[1] == 0.0
    assert abs(float(calibration.bias.sum())) < 1e-5


@given(probability_rows(20), st.lists(st.integers(0, CLASS_COUNT - 1), min_size=20, max_size=20))
def test_a_fit_is_never_worse_than_none_on_its_own_set(probabilities: np.ndarray, labels: list[int]) -> None:
    targets = np.array(labels, dtype=np.int64)
    calibration = fit_calibration(probabilities, targets, fitted_on="v")
    identity = balanced_nll(probabilities, targets, identity_calibration())
    assert balanced_nll(probabilities, targets, calibration) <= identity + 1e-6


@pytest.mark.parametrize(
    ("probabilities", "labels"),
    [
        (np.zeros((0, CLASS_COUNT), dtype=np.float32), np.zeros(0, dtype=np.int64)),
        (np.full((2, 6), 1 / 6, dtype=np.float32), np.zeros(2, dtype=np.int64)),
        (np.full((2, CLASS_COUNT), 1 / 7, dtype=np.float32), np.array([0, 7], dtype=np.int64)),
        (np.full((2, CLASS_COUNT), 1 / 7, dtype=np.float32), np.zeros(3, dtype=np.int64)),
    ],
    ids=["empty", "six classes", "label out of range", "label count"],
)
def test_impossible_fits_are_refused(probabilities: np.ndarray, labels: np.ndarray) -> None:
    with pytest.raises(InvalidValueError):
        fit_calibration(probabilities, labels, fitted_on="v")


@pytest.mark.parametrize(
    ("temperature", "bias", "fitted_on", "samples"),
    [
        (0.0, np.zeros(CLASS_COUNT, dtype=np.float32), "v", 1),
        (float("nan"), np.zeros(CLASS_COUNT, dtype=np.float32), "v", 1),
        (1.0, np.zeros(CLASS_COUNT, dtype=np.float64), "v", 1),
        (1.0, np.zeros(6, dtype=np.float32), "v", 1),
        (1.0, np.full(CLASS_COUNT, np.inf, dtype=np.float32), "v", 1),
        (1.0, np.zeros(CLASS_COUNT, dtype=np.float32), "", 1),
        (1.0, np.zeros(CLASS_COUNT, dtype=np.float32), "v", -1),
    ],
)
def test_an_impossible_calibration_is_refused(
    temperature: float, bias: np.ndarray, fitted_on: str, samples: int
) -> None:
    with pytest.raises(InvalidValueError):
        Calibration(temperature, bias, fitted_on, samples)


def test_applying_to_rows_of_another_width_is_refused() -> None:
    with pytest.raises(InvalidValueError, match="probabilities must be"):
        identity_calibration().apply(np.full((2, 6), 1 / 6, dtype=np.float32))


def test_a_calibration_round_trips_through_json() -> None:
    probabilities, labels = neutral_biased_set()
    calibration = fit_calibration(probabilities, labels, fitted_on="takes/validation seed 0")
    data = json.loads(json.dumps(calibration.to_json_dict()))
    assert set(data) == {"temperature", "bias", "fitted_on", "samples"}
    again = Calibration.from_json_dict(data)
    assert again.temperature == calibration.temperature
    np.testing.assert_array_equal(again.bias, calibration.bias)
    assert (again.fitted_on, again.samples) == (calibration.fitted_on, calibration.samples)
    data["bias"] = data["bias"][:6]
    with pytest.raises(InvalidValueError, match=r"calibration.bias must hold 7 numbers"):
        Calibration.from_json_dict(data)
