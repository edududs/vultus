"""Per-class calibration of a model's probabilities on the owner's validation takes (CAL-01, CAL-02).

`softmax(log p / T + b)`: a temperature `T` softens or sharpens every row, a bias `b` per class moves the
decision toward classes the model under-predicts for this face, camera and light. Both are fitted on
class-balanced negative log-likelihood, so a class with many validation faces does not drown a rare one.
"""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from vultus.shared.domain import InvalidValueError, as_array

from .arrays import CLASS_COUNT
from .json_fields import JsonFields

FLOOR = 1e-12
"""Probabilities are floored here before the log, so a hard zero stays finite."""
TEMPERATURES = tuple(sorted({1.0, *(float(t) for t in np.geomspace(0.5, 4.0, 36))}))
"""The temperature grid; it holds 1, so the fitted calibration is never worse than none on the fit set."""
BIAS_STEPS = 2000
BIAS_RATE = 0.5
BIAS_L2 = 1e-3


def _require(condition: bool, message: str) -> None:  # noqa: FBT001 - a predicate, not a flag
    if not condition:
        raise InvalidValueError(message)


def _softmax(logits: NDArray[np.float64]) -> NDArray[np.float64]:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _log_probabilities(probabilities: NDArray[np.float32]) -> NDArray[np.float64]:
    return np.log(np.maximum(probabilities.astype(np.float64), FLOOR))


@dataclass(frozen=True, slots=True, eq=False)
class Calibration:
    """`T > 0` and `bias (7,)` in `Expression` order; `fitted_on` names the data, `samples` its size. Owns
    `bias` (AD-012)."""

    temperature: float
    bias: NDArray[np.float32]
    fitted_on: str
    samples: int

    def __post_init__(self) -> None:
        _require(
            math.isfinite(self.temperature) and self.temperature > 0,
            f"temperature must be finite and > 0, got {self.temperature}",
        )
        bias = as_array(self.bias)
        _require(
            bias is not None
            and bias.dtype == np.float32
            and bias.shape == (CLASS_COUNT,)
            and bool(np.isfinite(bias).all()),
            f"bias must be {CLASS_COUNT} finite float32 values",
        )
        _require(bool(self.fitted_on), "fitted_on must name the data")
        _require(self.samples >= 0, f"samples must be >= 0, got {self.samples}")

    def apply(self, probabilities: NDArray[np.float32]) -> NDArray[np.float32]:
        """Calibrated rows for `(N, 7)` probabilities; float64 inside, float32 out."""
        _require(
            probabilities.ndim == 2 and probabilities.shape[1] == CLASS_COUNT,  # noqa: PLR2004 - (N, 7)
            f"probabilities must be (N, {CLASS_COUNT}), got {probabilities.shape}",
        )
        logits = _log_probabilities(probabilities) / self.temperature + self.bias.astype(np.float64)
        return _softmax(logits).astype(np.float32)

    def to_json_dict(self) -> dict[str, object]:
        return {
            "temperature": self.temperature,
            "bias": [float(value) for value in self.bias],
            "fitted_on": self.fitted_on,
            "samples": self.samples,
        }

    @classmethod
    def from_json_dict(cls, data: object, label: str = "calibration") -> "Calibration":
        fields = JsonFields(data, label)
        return cls(
            temperature=fields.number("temperature"),
            bias=np.array(fields.numbers("bias", CLASS_COUNT), dtype=np.float32),
            fitted_on=fields.text("fitted_on"),
            samples=fields.integer("samples"),
        )


def identity_calibration(fitted_on: str = "none", samples: int = 0) -> Calibration:
    return Calibration(1.0, np.zeros(CLASS_COUNT, dtype=np.float32), fitted_on, samples)


def balanced_nll(
    probabilities: NDArray[np.float32], labels: NDArray[np.int64], calibration: Calibration
) -> float:
    """Negative log-likelihood averaged within each present class, then over the present classes."""
    calibrated = calibration.apply(probabilities).astype(np.float64)
    losses = -np.log(np.maximum(calibrated[np.arange(len(labels)), labels], FLOOR))
    present = np.unique(labels)
    return float(np.mean([losses[labels == c].mean() for c in present]))


def _class_weights(labels: NDArray[np.int64]) -> NDArray[np.float64]:
    """Per-sample weights summing to 1, each present class carrying an equal share."""
    counts = np.bincount(labels, minlength=CLASS_COUNT).astype(np.float64)
    present = int((counts > 0).sum())
    return 1.0 / (counts[labels] * present)


def fit_calibration(
    probabilities: NDArray[np.float32], labels: NDArray[np.int64], *, fitted_on: str
) -> Calibration:
    """The calibration minimising class-balanced NLL on `(probabilities, labels)` (CAL-02): `T` the best of
    `TEMPERATURES` with no bias (ties: the smaller), then `b` by `BIAS_STEPS` steps of gradient descent on
    balanced NLL + `BIAS_L2`‖b‖², kept at sum 0 over the present classes; absent classes keep bias 0.
    Deterministic; never above the identity's balanced NLL on this set."""
    _require(
        probabilities.ndim == 2 and probabilities.shape[1] == CLASS_COUNT and len(probabilities) > 0,  # noqa: PLR2004
        f"probabilities must be (N >= 1, {CLASS_COUNT}), got {probabilities.shape}",
    )
    _require(
        labels.shape == (len(probabilities),) and bool(((labels >= 0) & (labels < CLASS_COUNT)).all()),
        f"labels must be {len(probabilities)} class indices in [0, {CLASS_COUNT})",
    )
    samples = len(labels)
    zero = np.zeros(CLASS_COUNT, dtype=np.float32)
    losses = [
        balanced_nll(probabilities, labels, Calibration(t, zero, fitted_on, samples)) for t in TEMPERATURES
    ]
    temperature = TEMPERATURES[int(np.argmin(losses))]

    scaled = _log_probabilities(probabilities) / temperature
    weights = _class_weights(labels)[:, None]
    targets = np.zeros_like(scaled)
    targets[np.arange(samples), labels] = 1.0
    present = np.bincount(labels, minlength=CLASS_COUNT) > 0
    bias = np.zeros(CLASS_COUNT, dtype=np.float64)
    for _ in range(BIAS_STEPS):
        gradient = (weights * (_softmax(scaled + bias) - targets)).sum(axis=0) + 2 * BIAS_L2 * bias
        gradient[~present] = 0.0
        gradient[present] -= gradient[present].mean()  # stay on sum(b) = 0, absent classes at 0
        bias -= BIAS_RATE * gradient
    return Calibration(temperature, bias.astype(np.float32), fitted_on, samples)
