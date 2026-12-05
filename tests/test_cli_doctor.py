"""DOC-01, DOC-02: `vlts doctor` reports one line per item and survives a broken probe."""

import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from vultus.capture.adapters.hardware.probe import CameraInfo, MonitorInfo
from vultus.cli.app import app
from vultus.cli.doctor import (
    LABEL_WIDTH,
    PROBES,
    cameras_status,
    exclusion_status,
    monitors_status,
    onnx_runtime_status,
    report,
)
from vultus.output.adapters.hardware.capture_exclusion import exclusion_support


def broken() -> str:
    msg = "no driver"
    raise RuntimeError(msg)


def test_each_probe_is_one_aligned_line_in_order() -> None:
    lines = report([("python", lambda: "3.13.13"), ("cameras", lambda: "none")])

    assert lines == ["python".ljust(LABEL_WIDTH) + "3.13.13", "cameras".ljust(LABEL_WIDTH) + "none"]


def test_a_probe_that_raises_reads_error_and_the_others_still_report() -> None:
    lines = report([("first", lambda: "ok"), ("cameras", broken), ("last", lambda: "fine")])

    assert lines == [
        "first".ljust(LABEL_WIDTH) + "ok",
        "cameras".ljust(LABEL_WIDTH) + "error: no driver",
        "last".ljust(LABEL_WIDTH) + "fine",
    ]


def test_the_report_covers_every_item_fr_11_asks_for() -> None:
    assert [label for label, _ in PROBES] == [
        "python",
        "vultus",
        "numpy",
        "opencv-python",
        "mss",
        "opencv gui",
        "cameras",
        "monitors",
        "capture exclusion",
        "onnx runtime",
    ]


def test_a_missing_onnx_runtime_reads_not_installed() -> None:
    assert onnx_runtime_status("vultus_no_such_runtime") == "not installed"


def test_an_installed_onnx_runtime_reports_its_version_and_providers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "vultus_stand_in_runtime.py").write_text(
        '__version__ = "9.9.9"\n\n\ndef get_available_providers():\n'
        '    return ["CUDAExecutionProvider", "CPUExecutionProvider"]\n'
    )
    monkeypatch.setattr(sys, "path", [str(tmp_path), *sys.path])

    status = onnx_runtime_status("vultus_stand_in_runtime")

    assert status == "9.9.9 (CUDAExecutionProvider, CPUExecutionProvider)"


def test_exclusion_status_says_available_or_why_not() -> None:
    reason = exclusion_support()

    assert exclusion_status() == ("available" if reason is None else f"unavailable: {reason}")


@pytest.mark.heavy
def test_vlts_doctor_reports_this_machine_and_exits_0() -> None:
    result = CliRunner().invoke(app, ["doctor"])

    assert result.exit_code == 0
    lines = {line[:LABEL_WIDTH].strip(): line[LABEL_WIDTH:] for line in result.stdout.splitlines()}
    assert set(lines) == {label for label, _ in PROBES}
    assert lines["cameras"].startswith("0 (")
    assert "1: " in lines["monitors"]
    assert "2: " in lines["monitors"]
    assert lines["monitors"].count(" primary") == 1  # DOC-03: exactly one primary monitor...
    assert (
        " at (0, 0) primary" in lines["monitors"]
    )  # ...the one at the origin, as Windows defines the primary
    assert lines["capture exclusion"] == "available"
    assert not any(value.startswith("error:") for value in lines.values())


def test_cameras_read_index_and_size_or_none() -> None:
    assert cameras_status(list) == "none"
    assert (
        cameras_status(lambda: [CameraInfo(0, 1280, 720), CameraInfo(1, 640, 480)])
        == "0 (1280x720), 1 (640x480)"
    )


def test_monitors_read_number_size_and_position_or_none() -> None:
    assert monitors_status(list) == "none"
    assert (
        monitors_status(
            lambda: [
                MonitorInfo(1, 1920, 1080, -1920, 0, primary=False),
                MonitorInfo(2, 1920, 1080, 0, 0, primary=True),
            ]
        )
        == "1: 1920x1080 at (-1920, 0), 2: 1920x1080 at (0, 0) primary"
    )
