"""STU-01, CMP-01..03: the Markdown tables of `vlts collect study` and `vlts compare`."""

import numpy as np

from vultus.cli.tables import EMPTY, CellResult, ModelRow, compare_table, split_line, study_table, tag_table
from vultus.learning.domain import (
    CLASS_COUNT,
    Calibration,
    ConfusionMatrix,
    FaceCropPolicy,
    GroupScore,
    TakeSplit,
)


def matrix_with_accuracy(correct: int, total: int = 10000) -> ConfusionMatrix:
    """All faces in class 0 (happy faces would do as well): `correct` right, the rest called class 1."""
    counts = np.zeros((CLASS_COUNT, CLASS_COUNT), dtype=np.int64)
    counts[0, 0], counts[0, 1] = correct, total - correct
    return ConfusionMatrix(counts)


def balanced(*diagonal: int) -> ConfusionMatrix:
    return ConfusionMatrix(np.diag(np.array(diagonal, dtype=np.int64)))


OWNER = balanced(5, 0, 3, 9, 4, 6, 8)  # no disgust face: its recall shows `—`
GROUPS = (GroupScore("far", OWNER), GroupScore("no far", None))
CALIBRATION = Calibration(1.25, np.array([0.5, 0, 0, -0.25, 0, 0, -0.25], dtype=np.float32), "v", 30)


def rows(*accuracies: int) -> list[ModelRow]:
    return [
        ModelRow(f"m{i}", CALIBRATION if i % 2 else None, OWNER, matrix_with_accuracy(correct), GROUPS)
        for i, correct in enumerate(accuracies)
    ]


def cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def test_rows_keep_the_given_order_with_delta_against_the_first() -> None:
    table = compare_table(rows(8738, 8800, 8538)).splitlines()
    assert [cells(line)[0] for line in table[2:]] == ["m0", "m1", "m2"]
    assert cells(table[2])[-2:] == ["+0.00 pp", ""]
    assert cells(table[3])[-2:] == ["+0.62 pp", ""]
    assert cells(table[4])[-2:] == ["-2.00 pp", ""]  # exactly -2 pp: within the guardrail (L-009)


def test_beyond_two_points_below_the_first_is_flagged() -> None:
    table = compare_table(rows(8738, 8537)).splitlines()
    assert cells(table[3])[-2:] == ["-2.01 pp", "guardrail"]


def test_a_calibrated_row_shows_t_and_b_and_an_uncalibrated_one_dashes() -> None:
    table = compare_table(rows(9000, 9000)).splitlines()
    plain, calibrated = cells(table[2]), cells(table[3])
    assert plain[1:3] == [EMPTY, EMPTY]
    assert calibrated[1:3] == ["1.250", "+0.50 +0.00 +0.00 -0.25 +0.00 +0.00 -0.25"]
    assert calibrated[3:5] == [f"{OWNER.balanced_accuracy:.4f}", f"{OWNER.accuracy:.4f}"]
    recalls = calibrated[5:12]
    assert recalls[1] == EMPTY  # no disgust in the owner test
    assert recalls[0] == "1.0000"


def test_an_empty_group_shows_a_dash_never_zero() -> None:
    table = tag_table(rows(9000)).splitlines()
    assert cells(table[0]) == ["model", "far", "no far"]
    assert cells(table[2]) == ["m0", f"{OWNER.balanced_accuracy:.4f}", EMPTY]


def test_the_study_marks_the_best_cell_and_counts_faces() -> None:
    results = [
        CellResult(FaceCropPolicy(), balanced(1, 1, 1, 1, 1, 1, 1), OWNER, GROUPS),
        CellResult(FaceCropPolicy(scale=1.4, aligned=True), balanced(2, 1, 1, 1, 1, 1, 1), OWNER, GROUPS),
    ]
    lines = study_table(results, best=1).splitlines()
    assert cells(lines[0])[:5] == ["crop", "val BA", "val acc", "test BA", "test acc"]
    assert cells(lines[0])[5:] == ["test BA far", "test BA no far"]
    assert cells(lines[2])[0] == "1.25 unaligned"
    assert cells(lines[3])[0] == "1.4 eye-line **best**"
    assert cells(lines[3])[-1] == EMPTY
    assert lines[-1] == f"validation 7 faces, test {OWNER.total} faces"  # every cell scores the same faces


def test_the_split_line_names_every_role() -> None:
    line = split_line(TakeSplit(3, ("a",), ("b", "c"), ("d",)))
    assert line == "split by take (seed 3): test a; validation b, c; train d"
