"""Markdown tables for `vlts collect study` and `vlts compare` (STU-01, CMP-01..03): pure formatting of
results the commands computed; an empty group shows `—`, never 0.0."""

from dataclasses import dataclass

from vultus.learning.domain import (
    Calibration,
    ConfusionMatrix,
    FaceCropPolicy,
    GroupScore,
    Role,
    TakeSplit,
    breaches_guardrail,
)
from vultus.shared.domain import Expression

EMPTY = "—"


@dataclass(frozen=True, slots=True)
class CellResult:
    """One study cell: the crop, its validation and test confusion, and test per condition group."""

    crop: FaceCropPolicy
    validation: ConfusionMatrix
    test: ConfusionMatrix
    groups: tuple[GroupScore, ...]


@dataclass(frozen=True, slots=True)
class ModelRow:
    """One compared model: its name, calibration, owner-test and FER+ test confusion, owner test per group."""

    name: str
    calibration: Calibration | None
    owner: ConfusionMatrix
    ferplus: ConfusionMatrix
    groups: tuple[GroupScore, ...]


def number(value: float | None) -> str:
    return EMPTY if value is None else f"{value:.4f}"


def group_ba(score: GroupScore) -> str:
    return number(None if score.matrix is None else score.matrix.balanced_accuracy)


def crop_name(crop: FaceCropPolicy) -> str:
    return f"{crop.scale:g} {'eye-line' if crop.aligned else 'unaligned'}"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
        *("| " + " | ".join(row) + " |" for row in rows),
    ]


def study_table(cells: list[CellResult], best: int) -> str:
    """STU-01: per cell, balanced accuracy and accuracy on validation and test, then test balanced accuracy
    per condition group; the chosen cell is marked."""
    groups = [score.name for score in cells[0].groups] if cells else []
    header = ["crop", "val BA", "val acc", "test BA", "test acc", *(f"test BA {name}" for name in groups)]
    rows = [
        [
            crop_name(cell.crop) + (" **best**" if index == best else ""),
            number(cell.validation.balanced_accuracy),
            number(cell.validation.accuracy),
            number(cell.test.balanced_accuracy),
            number(cell.test.accuracy),
            *(group_ba(score) for score in cell.groups),
        ]
        for index, cell in enumerate(cells)
    ]
    faces = f"validation {cells[0].validation.total} faces, test {cells[0].test.total} faces" if cells else ""
    return "\n".join([*_table(header, rows), "", faces])


def _bias(calibration: Calibration | None) -> str:
    return EMPTY if calibration is None else " ".join(f"{value:+.2f}" for value in calibration.bias)


def compare_table(rows: list[ModelRow]) -> str:
    """CMP-01, CMP-03: one row per model in the given order; Δ and the guardrail against the first row."""
    names = [expression.value for expression in Expression]
    header = [
        "model", "T", "b (" + " ".join(name[:3] for name in names) + ")", "own BA", "own acc",
        *(f"recall {name}" for name in names), "FER+ acc", "FER+ BA", "Δ FER+ acc", "guardrail",
    ]  # fmt: skip
    first = rows[0].ferplus.accuracy if rows else 0.0
    lines = [
        [
            row.name,
            EMPTY if row.calibration is None else f"{row.calibration.temperature:.3f}",
            _bias(row.calibration),
            number(row.owner.balanced_accuracy),
            number(row.owner.accuracy),
            *(
                number(float(recall)) if row.owner.support[i] else EMPTY
                for i, recall in enumerate(row.owner.recall)
            ),
            number(row.ferplus.accuracy),
            number(row.ferplus.balanced_accuracy),
            f"{(row.ferplus.accuracy - first) * 100:+.2f} pp",
            "guardrail" if breaches_guardrail(first, row.ferplus.accuracy) else "",
        ]
        for row in rows
    ]
    return "\n".join(_table(header, lines))


def tag_table(rows: list[ModelRow]) -> str:
    """CMP-02: owner-test balanced accuracy per condition group, per model."""
    groups = [score.name for score in rows[0].groups] if rows else []
    header = ["model", *groups]
    return "\n".join(_table(header, [[row.name, *(group_ba(score) for score in row.groups)] for row in rows]))


def split_line(split: TakeSplit) -> str:
    roles = "; ".join(f"{role.value} {', '.join(split.ids(role))}" for role in Role)
    return f"split by take (seed {split.seed}): {roles}"
