"""DAT-01..03 against the real pinned sources (downloads ~136 MB once into data/raw; heavy)."""

from pathlib import Path

import pytest

from vultus.learning.adapters.ferplus import fetch, prepare
from vultus.learning.domain import DropReason
from vultus.shared.domain import Expression

RAW = Path("data/raw")
# spec.md "FER+ majority counts": kept per class in Expression order, then dropped per reason
KEPT = {
    "train": (2100, 119, 532, 7287, 3014, 3149, 8740),
    "valid": (287, 24, 62, 865, 351, 415, 1182),
    "test": (273, 18, 83, 893, 384, 396, 1090),
}
DROPPED = {  # no-majority, contempt, unknown, not-a-face
    "train": (3423, 119, 76, 150),
    "valid": (367, 13, 13, 10),
    "test": (410, 16, 10, 16),
}


@pytest.mark.heavy
def test_real_ferplus_preparation_matches_the_spec_counts(tmp_path: Path) -> None:
    fetch(RAW)
    reports = prepare(RAW, tmp_path)
    for report in reports:
        assert tuple(report.kept.get(e, 0) for e in Expression) == KEPT[report.split]
        assert tuple(report.dropped.get(reason, 0) for reason in DropReason) == DROPPED[report.split]
        assert 0.6 < report.agreement < 0.7  # aligned mirror (shuffled would be ~0.18)
    assert [r.rows for r in reports] == [28709, 3589, 3589]
