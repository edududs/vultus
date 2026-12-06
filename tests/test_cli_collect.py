"""COL-01, COL-05..07, TAK-02..05, LST-01, LST-04, LST-05: `vlts collect` and `vlts collect list` end to end,
with the camera, YuNet and the window replaced by fakes and the take root in a tmp folder (L-002, L-007)."""

import json
import logging
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from tests.fakes import ListFrameSource, ScriptedCueDisplay, ScriptedFaceDetector
from tests.onnx_models import install
from tests.own_takes import write_take
from vultus.capture.application.ports import FrameSource
from vultus.capture.domain.errors import SourceUnavailableError
from vultus.cli import collect as collect_module
from vultus.cli.app import app
from vultus.cli.collect import TakeDecision, source_name, take_decision
from vultus.face.adapters.yunet import YUNET
from vultus.face.application.ports import FaceDetector
from vultus.face.domain import Face
from vultus.learning.adapters.takes import STAGING, read_takes
from vultus.output.application.ports import CueDisplay
from vultus.runtime.application.collection import CollectOutcome
from vultus.shared.domain import BoundingBox, Expression, Frame

runner = CliRunner()
FACE = Face(
    BoundingBox(20, 16, 44, 40),
    0.95,
    np.array([[28, 24], [36, 24], [32, 29], [29, 34], [35, 34]], dtype=np.float32),
)
SHORT = (
    *("--start-delay", "0", "--cue-seconds", "1", "--capture-seconds", "1"),
    *("--min-interval", "0", "--min-change", "0"),
)
"""[0, 1) cue · [1, 2) capture per expression; every capture frame kept."""


class Rig:
    """The seams of `vlts collect`: frames at 4 per second, one face in each, a window that may stop."""

    def __init__(  # noqa: PLR0913 - one knob per scenario
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        *,
        frames: int = 20,
        faces: bool = True,
        stop_after: int | None = None,
        interrupt_at: int | None = None,
        fault: BaseException | None = None,
    ) -> None:
        self.root = tmp_path / "collect"
        self.models = tmp_path / "models"
        self.opened: list[tuple[int, Path | None]] = []
        self.display = ScriptedCueDisplay(stop_after)
        self._frames = [
            Frame(i, i * 0.25, np.full((60, 64, 3), 9 * i, dtype=np.uint8)) for i in range(frames)
        ]
        self._faces = faces
        self._interrupt_at = interrupt_at
        self._fault = fault
        monkeypatch.setattr(collect_module, "YUNET", install(YUNET, self.models, b"yunet"))
        monkeypatch.setattr(collect_module, "open_take_source", self.open_source)
        monkeypatch.setattr(collect_module, "open_face_detector", self.open_detector)
        monkeypatch.setattr(collect_module, "open_cue_display", self.open_display)

    def open_source(self, camera: int, video: Path | None) -> FrameSource:
        self.opened.append((camera, video))
        if self._interrupt_at is None:
            return ListFrameSource(self._frames)
        return InterruptingSource(self._frames, self._interrupt_at, self._fault)

    def open_detector(self, path: Path) -> FaceDetector:
        assert path == YUNET.path_in(self.models)
        return ScriptedFaceDetector({i: [FACE] for i in range(len(self._frames))} if self._faces else {})

    def open_display(self) -> CueDisplay:
        return self.display

    def args(self, *extra: str) -> list[str]:
        return ["collect", "--root", str(self.root), "--models-dir", str(self.models), *SHORT, *extra]

    def staged(self) -> list[str]:
        staging = self.root / STAGING
        return sorted(p.name for p in staging.iterdir()) if staging.is_dir() else []


class InterruptingSource(ListFrameSource):
    """Frames, then `fault` raised on read `at + 1` (Ctrl-C by default)."""

    def __init__(self, frames: list[Frame], at: int, fault: BaseException | None = None) -> None:
        super().__init__(frames)
        self._at = at
        self._fault = fault or KeyboardInterrupt()
        self._reads = 0

    def read(self) -> Frame | None:
        self._reads += 1
        if self._reads > self._at:
            raise self._fault
        return super().read()


def test_a_complete_take_is_stored_with_its_tags_and_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = Rig(tmp_path, monkeypatch)

    result = runner.invoke(
        app, rig.args("--tag", "Glasses", "--tag", "far", "--expression", "sad", "--expression", "happy")
    )

    assert result.exit_code == 0, result.output
    takes = read_takes(rig.root).takes
    assert len(takes) == 1
    meta = takes[0].meta
    assert meta.tags == ("far", "glasses")
    assert meta.plan.expressions == (Expression.HAPPY, Expression.SAD)  # COL-07: canonical order
    assert meta.counts == (0, 0, 0, 4, 4, 0, 0)  # frames at 1.0..1.75 s and 3.0..3.75 s
    assert (meta.camera, meta.source) == (0, "camera 0")
    assert meta.resolution == (64, 60)
    assert f"take {meta.id} [far, glasses]: 8 faces (happy 4  sad 4)" in result.output
    assert rig.staged() == []
    assert rig.display.closed


def test_a_video_replaces_the_camera(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rig = Rig(tmp_path, monkeypatch)
    video = tmp_path / "dry.mp4"
    video.write_bytes(b"stand-in")

    result = runner.invoke(app, rig.args("--tag", "dry", "--expression", "happy", "--video", str(video)))

    assert result.exit_code == 0, result.output
    assert rig.opened == [(0, video)]
    meta = read_takes(rig.root).takes[0].meta
    assert (meta.camera, meta.source) == (None, "dry.mp4")


def test_a_user_stop_discards_the_take(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rig = Rig(tmp_path, monkeypatch, stop_after=6)
    result = runner.invoke(app, rig.args("--tag", "near"))
    assert result.exit_code == 0
    assert "stopped; take discarded" in result.output
    assert read_takes(rig.root).takes == ()
    assert rig.staged() == []


def test_ctrl_c_discards_the_take_and_exits_130(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rig = Rig(tmp_path, monkeypatch, interrupt_at=6)
    result = runner.invoke(app, rig.args("--tag", "near"))
    assert result.exit_code == 130
    assert "interrupted; take discarded" in result.output
    assert rig.staged() == []


def test_a_camera_lost_mid_take_discards_it_and_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = Rig(
        tmp_path, monkeypatch, interrupt_at=6, fault=SourceUnavailableError("camera 0 stopped answering")
    )
    result = runner.invoke(app, rig.args("--tag", "near"))
    assert result.exit_code == 1
    assert "camera 0 stopped answering; take discarded" in result.output
    assert rig.staged() == []
    assert read_takes(rig.root).takes == ()


def test_an_unexpected_error_mid_take_discards_it_and_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = Rig(tmp_path, monkeypatch, interrupt_at=6, fault=RuntimeError("driver bug"))
    result = runner.invoke(app, rig.args("--tag", "near"))
    assert isinstance(result.exception, RuntimeError)
    assert rig.staged() == []
    assert read_takes(rig.root).takes == ()


def test_a_source_that_ends_early_discards_the_take(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rig = Rig(tmp_path, monkeypatch, frames=6)  # 1.25 s of frames for a 14 s plan
    result = runner.invoke(app, rig.args("--tag", "near"))
    assert result.exit_code == 1
    assert "the source ended before the plan; take discarded" in result.output
    assert rig.staged() == []
    assert read_takes(rig.root).takes == ()


def test_a_take_without_a_face_is_discarded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rig = Rig(tmp_path, monkeypatch, faces=False)
    result = runner.invoke(app, rig.args("--tag", "near", "--expression", "happy"))
    assert result.exit_code == 1
    assert "no face was kept; take discarded" in result.output
    assert rig.staged() == []


def test_a_bad_tag_is_a_usage_error_before_anything_opens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = Rig(tmp_path, monkeypatch)
    result = runner.invoke(app, rig.args("--tag", "near", "--tag", "two words"))
    assert result.exit_code == 2
    assert "two words" in result.output
    assert rig.opened == []
    assert not rig.root.exists()


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--video", "missing.mp4"], "is not a file"),
        (["--camera", "1", "--video", "x.mp4"], "exclude each other"),
        (["--capture-seconds", "0"], "capture_seconds"),
    ],
)
def test_impossible_options_are_usage_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: list[str], message: str
) -> None:
    rig = Rig(tmp_path, monkeypatch)
    result = runner.invoke(app, [*rig.args("--tag", "near"), *extra])
    assert result.exit_code == 2
    assert message in result.output
    assert rig.opened == []


def test_missing_yunet_stops_before_writing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rig = Rig(tmp_path, monkeypatch)
    YUNET.path_in(rig.models).unlink()
    result = runner.invoke(app, rig.args("--tag", "near"))
    assert result.exit_code == 1
    assert "run: vlts models pull yunet" in result.output
    assert not rig.root.exists()
    assert rig.opened == []


def test_no_tag_warns_and_still_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    rig = Rig(tmp_path, monkeypatch)
    with caplog.at_level(logging.WARNING):
        result = runner.invoke(app, rig.args("--expression", "happy"))
    assert result.exit_code == 0, result.output
    assert "no condition tag" in caplog.text
    assert read_takes(rig.root).takes[0].meta.tags == ()


def test_take_decisions() -> None:
    assert take_decision(CollectOutcome.COMPLETED, 1) == TakeDecision(
        keep=True, exit_code=0, message="take complete"
    )
    assert take_decision(CollectOutcome.COMPLETED, 0).exit_code == 1
    assert not take_decision(CollectOutcome.STOPPED, 50).keep
    assert take_decision(CollectOutcome.SOURCE_ENDED, 50).exit_code == 1
    assert source_name(2, None) == "camera 2"
    assert source_name(0, Path("a/dry.mp4")) == "dry.mp4"


# --- list -------------------------------------------------------------------------------------------


def test_list_shows_takes_tags_sizes_counts_and_totals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = Rig(tmp_path, monkeypatch)
    assert runner.invoke(app, rig.args("--tag", "far", "--expression", "happy")).exit_code == 0
    (rig.root / STAGING / "20261207-120000").mkdir()
    (rig.root / "20261207-130000").mkdir()

    result = runner.invoke(app, ["collect", "list", "--root", str(rig.root)])

    assert result.exit_code == 0, result.output
    take = read_takes(rig.root).takes[0].meta
    row = next(line for line in result.output.splitlines() if line.startswith(take.id))
    assert row.split() == [take.id, "far", "24", "0", "0", "0", "4", "0", "0", "0", "4", "-"]  # no split yet
    totals = next(line for line in result.output.splitlines() if line.startswith("1 takes"))
    assert totals.split() == ["1", "takes", "0", "0", "0", "4", "0", "0", "0", "4"]
    assert "split (seed 0): none yet - need at least 3 takes, have 1" in result.output
    assert "missing: 1 takes: 8 are the minimum to train" in result.output
    assert "missing: tag far: 1 take (3 needed to test, validate and train on it)" in result.output
    assert f"missing: take {take.id}: happy has 4 faces (< 20)" in result.output
    assert "abandoned, ignored" in result.output
    assert "20261207-120000" in result.output
    assert "unreadable take folder 20261207-130000" in result.output


def test_list_of_an_empty_root(tmp_path: Path) -> None:
    result = runner.invoke(app, ["collect", "list", "--root", str(tmp_path / "none")])
    assert result.exit_code == 0
    assert "no complete take in" in result.output


def test_list_names_an_unreadable_sidecar(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rig = Rig(tmp_path, monkeypatch)
    assert runner.invoke(app, rig.args("--tag", "far", "--expression", "happy")).exit_code == 0
    take = read_takes(rig.root).takes[0]
    (take.folder / "happy" / "0002.json").write_text(json.dumps({"x": 1}), encoding="utf-8")
    result = runner.invoke(app, ["collect", "list", "--root", str(rig.root)])
    assert result.exit_code == 1
    assert "0002.json" in result.output


def test_list_shows_the_split_by_take_and_the_faces_per_tag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = Rig(tmp_path, monkeypatch)
    for tags in (["near"], ["near"], ["far"], ["far"], ["near"]):
        args = [arg for tag in tags for arg in ("--tag", tag)]
        assert runner.invoke(app, rig.args(*args, "--expression", "happy")).exit_code == 0

    result = runner.invoke(app, ["collect", "list", "--root", str(rig.root), "--split-seed", "3"])

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert next(line for line in lines if line.startswith("far ")).split() == [
        *("far", "2", "0", "0", "0", "8", "0", "0", "0", "8")
    ]
    assert next(line for line in lines if line.startswith("near ")).split()[1] == "3"
    split_line = next(line for line in lines if line.startswith("split (seed 3): "))
    roles = [line.split()[-1] for line in lines if line[:8].isdigit() and len(line.split()) == 12]
    assert sorted(roles) == ["test", "test", "train", "train", "validation"]
    assert "test " in split_line
    assert "validation " in split_line


def test_list_rows_are_sorted_by_take_id_whatever_the_write_order(tmp_path: Path) -> None:
    """LST-01."""
    root = tmp_path / "collect"
    ids = [write_take(root, minute) for minute in (2, 0, 1)]

    result = runner.invoke(app, ["collect", "list", "--root", str(root)])

    assert result.exit_code == 0, result.output
    rows = [line.split()[0] for line in result.output.splitlines() if line.split() and line.split()[0] in ids]
    assert rows == sorted(ids)
    assert rows != ids
