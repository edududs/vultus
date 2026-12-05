import math
from dataclasses import dataclass

from vultus.shared.domain import InvalidValueError, is_finite_non_negative, is_unit_interval


def _require(condition: bool, message: str) -> None:  # noqa: FBT001 - a predicate, not a flag
    if not condition:
        raise InvalidValueError(message)


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """How to train the expression model. Defaults are the FER+ recipe."""

    epochs: int = 60
    batch_size: int = 128
    learning_rate: float = 2e-3
    weight_decay: float = 0.05
    label_smoothing: float = 0.1
    class_weight_power: float = 0.5
    seed: int = 0

    def __post_init__(self) -> None:
        _require(self.epochs >= 1, f"epochs must be >= 1, got {self.epochs}")
        _require(self.batch_size >= 1, f"batch_size must be >= 1, got {self.batch_size}")
        _require(
            math.isfinite(self.learning_rate) and self.learning_rate > 0,
            f"learning_rate must be finite and > 0, got {self.learning_rate}",
        )
        _require(
            is_finite_non_negative(self.weight_decay),
            f"weight_decay must be finite and >= 0, got {self.weight_decay}",
        )
        _require(
            0.0 <= self.label_smoothing < 1.0,
            f"label_smoothing must be in [0, 1), got {self.label_smoothing}",
        )
        _require(
            0.0 <= self.class_weight_power <= 1.0,
            f"class_weight_power must be in [0, 1], got {self.class_weight_power}",
        )
        _require(self.seed >= 0, f"seed must be >= 0, got {self.seed}")


@dataclass(frozen=True, slots=True)
class EpochReport:
    """What one epoch did: mean training loss and accuracy on the validation set."""

    epoch: int
    train_loss: float
    val_accuracy: float
    seconds: float

    def __post_init__(self) -> None:
        _require(self.epoch >= 1, f"epoch must be >= 1, got {self.epoch}")
        _require(
            is_finite_non_negative(self.train_loss), f"train_loss must be finite >= 0, got {self.train_loss}"
        )
        _require(
            is_unit_interval(self.val_accuracy), f"val_accuracy must be in [0, 1], got {self.val_accuracy}"
        )
        _require(is_finite_non_negative(self.seconds), f"seconds must be finite >= 0, got {self.seconds}")


@dataclass(frozen=True, slots=True)
class TrainingSummary:
    """The outcome of a fit: which epoch's weights were kept and how they scored on validation."""

    best_epoch: int
    best_val_accuracy: float
    epochs: int
    device: str

    def __post_init__(self) -> None:
        _require(self.epochs >= 1, f"epochs must be >= 1, got {self.epochs}")
        _require(
            1 <= self.best_epoch <= self.epochs,
            f"best_epoch must be in [1, {self.epochs}], got {self.best_epoch}",
        )
        _require(
            is_unit_interval(self.best_val_accuracy),
            f"best_val_accuracy must be in [0, 1], got {self.best_val_accuracy}",
        )
        _require(bool(self.device), "device must be named")


def is_better(candidate: float, best: float) -> bool:
    """Whether a validation accuracy replaces the best so far: only when strictly higher, so on ties the
    earlier epoch is kept (TRN-04)."""
    return candidate > best
