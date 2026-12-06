"""CLI-01, CLI-02, REC-03..05 and the edge cases of `vlts run`, end to end and headless (`--no-window`)."""

import re
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from tests.fakes import ListFrameSource, RecordingWindow
from tests.golden import GOLDEN_FRAMES, GOLDEN_HEIGHT, GOLDEN_WIDTH, golden_frame
from vultus.cli import run as run_module
from vultus.cli.app import app
from vultus.cli.run import SourceKind, WindowOptions, window_options
from vultus.shared.domain import Frame

runner = CliRunner()
SUMMARY = re.compile(r"frames: (\d+)  fps: (\d+\.\d)\n")


def vlts(*args: str | Path) -> tuple[int, str, str]:
    """`vlts run` as M1 specified it: capture, show and record, without person detection (M2)."""
    result = runner.invoke(app, ["run", "--no-detect", *map(str, args)])
    return result.exit_code, result.stdout, result.stderr


def plain(text: str) -> str:
    """Typer's error box without its borders, words joined back across wrapped lines."""
    return " ".join(re.sub(r"[─-╿]", " ", text).split())


def decoded_frames(path: Path) -> list[tuple[int, ...]]:
    capture = cv2.VideoCapture(str(path))
    shapes: list[tuple[int, ...]] = []
    while True:
        ok, image = capture.read()
        if not ok:
            break
        shapes.append(np.asarray(image).shape)
    capture.release()
    return shapes


def test_a_video_runs_to_its_end_and_prints_the_summary(golden_video: Path, tmp_path: Path) -> None:
    code, out, _ = vlts("--source", "video", "--path", golden_video, "--no-window")

    assert code == 0
    summary = SUMMARY.fullmatch(out)
    assert summary is not None
    assert int(summary[1]) == GOLDEN_FRAMES
    assert list(tmp_path.iterdir()) == []  # REC-04: nothing written without --record


@pytest.mark.parametrize("name", ["out.mp4", "OUT.AVI"])
def test_record_writes_every_frame_at_the_source_size(golden_video: Path, tmp_path: Path, name: str) -> None:
    code, out, _ = vlts(
        "--source", "video", "--path", golden_video, "--no-window", "--record", tmp_path / name
    )

    assert code == 0
    assert out.startswith(f"frames: {GOLDEN_FRAMES}  fps: ")
    assert decoded_frames(tmp_path / name) == [(GOLDEN_HEIGHT, GOLDEN_WIDTH, 3)] * GOLDEN_FRAMES


def test_an_image_is_one_frame(golden_image: Path) -> None:
    code, out, _ = vlts("--source", "image", "--path", golden_image, "--no-window")

    assert (code, out[: len("frames: 1  ")]) == (0, "frames: 1  ")


def test_a_video_without_frames_runs_zero_frames(tmp_path: Path) -> None:
    empty = tmp_path / "empty.avi"
    cv2.VideoWriter(str(empty), cv2.VideoWriter.fourcc(*"MJPG"), 30.0, (160, 120)).release()

    code, out, _ = vlts("--source", "video", "--path", empty, "--no-window")

    assert (code, out) == (0, "frames: 0  fps: 0.0\n")


@pytest.mark.parametrize(
    ("args", "complaint"),
    [
        (["--source", "webcam", "--path", "{video}"], "--path is only for"),
        (["--source", "screen", "--path", "{video}"], "--path is only for"),
        (["--source", "video", "--path", "{video}", "--camera", "0"], "--camera is only for"),
        (["--source", "webcam", "--monitor", "1"], "--monitor is only for"),
        (["--source", "video"], "needs --path"),
        (["--source", "image"], "needs --path"),
        (["--source", "video", "--path", "{missing}"], "is not a file"),
        (["--source", "video", "--path", "{video}", "--record", "{out}.mkv"], ".mp4 or .avi"),
        (["--source", "tv"], "tv"),
        (["--path", "{video}"], "--source"),
        (["--source", "webcam", "--camera", "-1"], "--camera"),
        (["--source", "screen", "--monitor", "-1"], "--monitor"),
    ],
)
def test_usage_errors_exit_2_before_anything_opens(
    golden_video: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, args: list[str], complaint: str
) -> None:
    opened: list[str] = []
    for name in ("WebcamSource", "ScreenSource", "VideoFileSource", "ImageFileSource"):
        # finite stand-ins: a check that stopped refusing would run to the end, not hang on a live device
        monkeypatch.setattr(run_module, name, stand_in(name, opened))
    values = {
        "video": golden_video,
        "missing": tmp_path / "missing.mp4",
        "out": tmp_path / "out",
    }

    code, out, err = vlts(*(arg.format(**values) for arg in args), "--no-window")

    assert code == 2
    assert complaint in plain(err)
    assert out == ""
    assert opened == []
    assert list(tmp_path.iterdir()) == []


def test_a_missing_record_directory_is_created(golden_video: Path, tmp_path: Path) -> None:
    """REC-03 (amended): `--record runs/a/out.mp4` works without creating `runs/a` first."""
    target = tmp_path / "runs" / "a" / "out.mp4"

    code, _, _ = vlts("--source", "video", "--path", golden_video, "--record", target, "--no-window")

    assert code == 0
    assert decoded_frames(target) == [(GOLDEN_HEIGHT, GOLDEN_WIDTH, 3)] * GOLDEN_FRAMES


def test_a_record_directory_that_cannot_be_created_exits_2_before_anything_opens(
    golden_video: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REC-03: a file where the directory should be is a usage error."""
    opened: list[str] = []
    monkeypatch.setattr(run_module, "VideoFileSource", stand_in("VideoFileSource", opened))
    blocker = tmp_path / "blocker"
    blocker.write_text("a file, not a directory", encoding="utf-8")

    code, out, err = vlts(
        "--source", "video", "--path", golden_video, "--record", blocker / "out.mp4", "--no-window"
    )

    assert (code, out, opened) == (2, "", [])
    assert "--record" in plain(err)
    assert "cannot create directory" in plain(err)


def test_an_undecodable_video_exits_1_naming_it(tmp_path: Path) -> None:
    garbage = tmp_path / "garbage.mp4"
    garbage.write_bytes(b"not a video" * 100)

    code, out, err = vlts("--source", "video", "--path", garbage, "--no-window")

    assert code == 1
    assert out == ""
    assert err.startswith("vlts: error: ")
    assert "garbage.mp4" in err


def stand_in(name: str, opened: list[str]) -> Callable[..., ListFrameSource]:
    def open_source(*_: object, **__: object) -> ListFrameSource:
        opened.append(name)
        return ListFrameSource([Frame(0, 0.0, golden_frame(0))])

    return open_source


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("webcam", WindowOptions(exclude_from_capture=False, paced=False)),
        ("video", WindowOptions(exclude_from_capture=False, paced=True)),
        ("image", WindowOptions(exclude_from_capture=False, paced=False)),
        ("screen", WindowOptions(exclude_from_capture=True, paced=False)),
    ],
)
def test_only_the_screen_is_hidden_from_capture_and_only_a_video_is_paced(
    source: str, expected: WindowOptions
) -> None:
    assert window_options(SourceKind(source)) == expected


class ExplodingSource(ListFrameSource):
    """Plays its frames, then fails the way `exception` says."""

    instances: list["ExplodingSource"] = []  # noqa: RUF012 - test-local registry

    def __init__(self, frames: list[Frame], exception: BaseException) -> None:
        super().__init__(frames)
        self._exception = exception
        ExplodingSource.instances.append(self)

    def read(self) -> Frame | None:
        frame = super().read()
        if frame is None:
            raise self._exception
        return frame


def test_ctrl_c_closes_everything_and_exits_130(
    golden_video: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ExplodingSource.instances.clear()
    frames = [Frame(index, index / 30, golden_frame(index)) for index in range(3)]

    def interrupted_video(_: Path) -> ExplodingSource:
        return ExplodingSource(frames, KeyboardInterrupt())

    monkeypatch.setattr(run_module, "VideoFileSource", interrupted_video)
    record = tmp_path / "partial.mp4"

    code, out, err = vlts("--source", "video", "--path", golden_video, "--no-window", "--record", record)

    assert (code, out, err) == (130, "", "interrupted\n")
    assert ExplodingSource.instances[0].closed
    assert len(decoded_frames(record)) == 3  # the recorder was closed: the file is complete


def test_a_frame_size_change_while_recording_exits_1_and_closes_the_source(
    golden_video: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ExplodingSource.instances.clear()
    frames = [Frame(0, 0.0, golden_frame(0)), Frame(1, 1 / 30, golden_frame(1, width=320, height=240))]

    def resizing_video(_: Path) -> ExplodingSource:
        return ExplodingSource(frames, AssertionError("never read this far"))

    monkeypatch.setattr(run_module, "VideoFileSource", resizing_video)

    code, _, err = vlts(
        "--source", "video", "--path", golden_video, "--no-window", "--record", tmp_path / "x.mp4"
    )

    assert code == 1
    assert "size changed" in err
    assert ExplodingSource.instances[0].closed


@pytest.mark.heavy
def test_an_image_stays_on_screen_until_the_user_quits(golden_image: Path) -> None:
    import ctypes  # noqa: PLC0415 - Windows-only, heavy test only
    import threading  # noqa: PLC0415
    import time  # noqa: PLC0415

    from vultus.output.adapters.hardware.capture_exclusion import find_own_window  # noqa: PLC0415

    pressed_at: list[float] = []

    def quit_after(seconds: float) -> None:
        time.sleep(seconds)
        hwnd = find_own_window("Vultus")
        if hwnd is not None:  # no window any more: the run did not hold it; asserted below
            pressed_at.append(time.perf_counter())
            ctypes.WinDLL("user32").PostMessageW(hwnd, 0x0102, ord("q"), 0)  # WM_CHAR

    presser = threading.Thread(target=quit_after, args=(0.6,))
    presser.start()
    code, out, _ = vlts("--source", "image", "--path", golden_image)
    returned_at = time.perf_counter()
    presser.join()

    assert (code, out[: len("frames: 1  ")]) == (0, "frames: 1  ")
    assert pressed_at, "the window was gone before the user pressed q"
    assert 0 <= returned_at - pressed_at[0] < 0.5  # held until q, and q is what ended it


@pytest.mark.heavy
@pytest.mark.parametrize(
    ("args", "complaint"),
    [
        (["--source", "screen", "--monitor", "99"], "monitor 99"),
        (["--source", "webcam", "--camera", "99"], "camera 99"),
    ],
)
def test_an_unknown_device_exits_1_naming_it(args: list[str], complaint: str) -> None:
    code, _, err = vlts(*args, "--no-window")

    assert code == 1
    assert complaint in err


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("webcam", {"exclude_from_capture": False, "paced": False}),
        ("video", {"exclude_from_capture": False, "paced": True}),
        ("image", {"exclude_from_capture": False, "paced": False}),
        ("screen", {"exclude_from_capture": True, "paced": False}),
    ],
)
def test_run_builds_the_window_with_the_options_of_its_source(
    golden_video: Path,
    golden_image: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    expected: dict[str, bool],
) -> None:
    RecordingWindow.reset()
    monkeypatch.setattr(run_module, "LiveWindow", RecordingWindow)
    for name in ("WebcamSource", "ScreenSource"):
        monkeypatch.setattr(run_module, name, stand_in(name, []))
    path = {"video": ["--path", str(golden_video)], "image": ["--path", str(golden_image)]}.get(source, [])

    code, _, _ = vlts("--source", source, *path)

    assert code == 0
    assert RecordingWindow.built == [expected]
    assert RecordingWindow.holds == (1 if source == "image" else 0)  # only a still image is held (CLI-02)


@pytest.mark.heavy
def test_closing_the_window_ends_an_image_hold(golden_image: Path) -> None:
    import ctypes  # noqa: PLC0415 - Windows-only, heavy test only
    import threading  # noqa: PLC0415
    import time  # noqa: PLC0415

    from vultus.output.adapters.hardware.capture_exclusion import find_own_window  # noqa: PLC0415

    closed_at: list[float] = []

    def close_after(seconds: float) -> None:
        time.sleep(seconds)
        hwnd = find_own_window("Vultus")
        if hwnd is not None:
            closed_at.append(time.perf_counter())
            ctypes.WinDLL("user32").PostMessageW(hwnd, 0x0010, 0, 0)  # WM_CLOSE: the title-bar X

    closer = threading.Thread(target=close_after, args=(0.6,))
    closer.start()
    code, _, _ = vlts("--source", "image", "--path", golden_image)
    returned_at = time.perf_counter()
    closer.join()

    assert code == 0
    assert closed_at, "the window was gone before the user closed it"
    assert 0 <= returned_at - closed_at[0] < 0.5


@pytest.mark.parametrize(("args", "monitor"), [([], None), (["--monitor", "2"], 2), (["--monitor", "0"], 0)])
def test_the_screen_source_gets_the_monitor_asked_for_or_none_for_the_primary(
    monkeypatch: pytest.MonkeyPatch, args: list[str], monitor: int | None
) -> None:
    asked: list[int | None] = []

    def screen(requested: int | None) -> ListFrameSource:
        asked.append(requested)
        return ListFrameSource([Frame(0, 0.0, golden_frame(0))])

    monkeypatch.setattr(run_module, "ScreenSource", screen)

    code, _, _ = vlts("--source", "screen", *args, "--no-window")

    assert (code, asked) == (0, [monitor])
