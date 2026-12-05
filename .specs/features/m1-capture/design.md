# M1 — Capture & Display Design

**Spec**: `.specs/features/m1-capture/spec.md` · **Brief**: `brief.md` (binding)
**Status**: Approved (project master, checkpoint 1, 2026-12-05)

Conforms to AD-001..AD-012. No AD is superseded. No new project-level decision is proposed; the only
contract change is additive (`FrameSource.read()` after `close()` returns `None`).

---

## Architecture Overview

```mermaid
graph LR
  subgraph cli[cli — composition root]
    RUN[run.py: vlts run] --- DOC[doctor.py: vlts doctor]
  end
  subgraph capture
    CD[domain: video_timestamp,<br/>SourceUnavailableError]
    CA[adapters: VideoFileSource, ImageFileSource]
    CH[adapters/hardware: WebcamSource,<br/>ScreenSource, probes]
  end
  subgraph output
    OD[domain: labels/colours, FpsMeter,<br/>display_delay, frames_due, fourcc_for,<br/>signal_for_key, fit_within, RecordingError]
    OA[adapters: FrameAnnotator, VideoFileSink]
    OH[adapters/hardware: LiveWindow,<br/>capture_exclusion ctypes]
  end
  subgraph runtime
    RA[application: SequentialPipelineRunner,<br/>empty_analysis]
  end
  RUN --> CA & CH & OA & OH & RA
  DOC --> CH & OH
  CA & CH --> CD
  OA & OH --> OD
  RA -. ports .-> capture & output
```

Data flow per frame (RUN-01): `source.read()` → `empty_analysis(frame)` → event sinks (none in M1) →
`window.show` / `recorder.show` (each annotates its own reused canvas) → next `read()`. No queue anywhere.

```
src/vultus/
├── capture/
│   ├── domain/{errors.py, timing.py}
│   └── adapters/{opencv.py, video.py, image.py, hardware/{webcam.py, screen.py, probe.py}}
├── output/
│   ├── domain/{errors.py, annotation.py, fps.py, pacing.py, recording.py, keys.py, layout.py}
│   └── adapters/{annotate.py, video.py, hardware/{window.py, capture_exclusion.py}}
├── runtime/application/{sequential.py, analysis.py}
└── cli/{app.py (+2 registrations), run.py, doctor.py}
tests/
├── golden.py                                      synthetic golden video/image writers (TST-03)
├── capture/{test_frame_source_contract.py, test_timing.py, test_video_source.py, test_image_source.py}
├── output/{test_frame_sink_contract.py, test_annotation.py, test_fps.py, test_pacing.py,
│           test_recording.py, test_keys.py, test_layout.py, test_video_sink.py, test_window.py (heavy)}
├── runtime/test_sequential_runner.py
└── test_cli_run.py · test_cli_doctor.py
```

---

## Spike results (checkpoint-1 item)

| Question | Result | Consequence |
| -------- | ------ | ----------- |
| HWND of a HighGUI window | `cv2.namedWindow` + `imshow` + `waitKey` → `FindWindowW(None, title)` returns the top-level window (class `Main HighGUI class`); OpenCV 5.1 GUI backend on Windows is `WIN32` | Lookup by title works; design uses `EnumWindows` filtered by **own PID + title** so a second Vultus (or any window titled "Vultus") is never touched |
| `SetWindowDisplayAffinity(hwnd, 0x11)` | Returns TRUE, reads back `0x11`; `mss` grab over the window: magenta (255,0,255) before → desktop (~29,29,28) after; survives later `imshow` | Set once, right after the window is first shown |
| Window close detection | `getWindowProperty(title, WND_PROP_VISIBLE)` 1.0 → 0.0 after destroy | `STOP` when `< 1` |
| Webcam backend | MSMF open 0.34 s / first 720p frame 0.88 s; DSHOW 1.0 s / 2.1–2.6 s; both ~30 FPS; `BUFFERSIZE` unsupported by both; MSMF returns a fresh frame after a stall, DSHOW a stale one | **MSMF**, request 1280×720 |
| mss 10.2 | `mss.mss()` deprecated → `mss.MSS()`; `grab(monitor)` → BGRA `H×W×4` uint8; 1080p grab+convert ≈ 54 FPS | `MSS()`, `cv2.cvtColor(BGRA2BGR)` |
| VideoWriter | `cv2.VideoWriter.fourcc(*"mp4v")` writes `.mp4` the reader decodes frame-exact; missing file → `isOpened() False`; `imread` missing → `None` | Golden video via `mp4v`; open checks raise `SourceUnavailableError` |

---

## Code Reuse Analysis

| Component | Location | How to use |
| --------- | -------- | ---------- |
| `FrameSource`, `FrameSink`, `EventSink`, `PipelineRunner` ports | `*/application/ports.py` | Implemented as-is; `FrameSource.read` docstring gains "after `close()`, `None`" |
| `Frame`, `SceneAnalysis`, `PersonObservation`, `FaceObservation`, `ExpressionReading`, `VultusError`, `as_array`, `is_finite_non_negative` | `shared.domain` | Adapter boundary builds `Frame`s; renderer reads `SceneAnalysis`; errors subclass `VultusError` |
| `SinkSignal`, `RunStats` | `output.domain`, `runtime.domain` | Returned by sinks / runner |
| `SequentialPipelineRunner` fake | `tests/fakes.py` | **Moved** to `runtime/application/sequential.py` (it already is the M1 runner); fakes keep the other nine; `test_port_conformance.py`/`test_smoke.py` import the real one |
| `ListFrameSource`, `RecordingFrameSink`, `RecordingEventSink` | `tests/fakes.py` | First subjects of the contract classes; fakes of the runner tests |
| Architecture guard | `tests/test_architecture.py` | Unchanged: cv2/mss only under `adapters/` and `cli/`; `ctypes` is stdlib but still lives in `output/adapters/hardware/` |
| `.coveragerc` | repo | `*/adapters/hardware/*` omitted: webcam, screen, probes, window, ctypes |

### Integration points

| System | Integration |
| ------ | ----------- |
| `cli/app.py` | Two additive lines each: `from vultus.cli import doctor, run` and `app.command()(...)` registrations; carry-over: `del version` → parameter renamed `_version` (ruff's dummy-arg pattern), no other change |
| `pyproject.toml` / `uv.lock` | `uv add opencv-python mss` only (additive; lane B resolves conflicts) |

---

## Components

### capture.domain

- `SourceUnavailableError(VultusError)` — a source could not be opened (`errors.py`).
- `DEFAULT_VIDEO_FPS = 30.0`; `video_timestamp(index: int, nominal_fps: float) -> float` = `index / fps`, where
  `fps = nominal_fps` if finite and `> 0` else `DEFAULT_VIDEO_FPS` (`timing.py`, CAP-03).
- `default_monitor(primary_flags: Sequence[bool]) -> int` — number of the first physical monitor flagged primary,
  1 when none is (`monitors.py`, CAP-07; added after verification).

### capture.adapters (covered by the fast gate)

- `opencv.py` — `bgr_image(image: object) -> NDArray[np.uint8]`: narrows OpenCV's `MatLike` to a BGR `uint8`
  array (raises `SourceUnavailableError` otherwise). Shared by the three OpenCV sources.
- `VideoFileSource(path: Path)` — `cv2.VideoCapture(str(path))`; not opened → `SourceUnavailableError(path)`.
  `read()`: next decoded frame as `Frame(i, video_timestamp(i, CAP_PROP_FPS), image)`; at EOF releases the
  capture and returns `None` forever (CAP-03). `close()` releases once; later `read()` → `None` (CAP-02).
- `ImageFileSource(path: Path)` — decodes eagerly at construction with `cv2.imdecode(np.fromfile(path), IMREAD_COLOR)`
  (Unicode-safe on Windows; colour mode converts gray/alpha to BGR); undecodable → `SourceUnavailableError`.
  First `read()` → `Frame(0, 0.0, image)`, then `None` (CAP-04).

### capture.adapters.hardware (coverage omit, `heavy` contract tests)

- `WebcamSource(index: int, *, width=1280, height=720, clock=time.monotonic)` — `cv2.VideoCapture(index, CAP_MSMF)`,
  sets width/height; not opened → `SourceUnavailableError("camera N could not be opened")`. `read()` failure →
  one `logging` warning, then `None` forever. Timestamp = `clock() − opened_at` (CAP-05).
- `ScreenSource(monitor: int | None = None, *, clock=time.monotonic)` — `mss.MSS()` (which makes the process
  DPI-aware — the CLI opens the source before the window, so both agree on pixel coordinates); `None` →
  `default_monitor(is_primary flags)`, exposed as `.monitor` (CAP-07); `monitor ∉ [0, len(monitors))` →
  `SourceUnavailableError` listing the monitors. `read()` = `grab(monitors[n])` → `cvtColor(BGRA2BGR)` (CAP-06).
- `probe.py` — `openable_cameras(limit=5) -> list[CameraInfo]` (index, width, height; stops at first failure),
  `monitors() -> list[MonitorInfo]` (number, width, height, left, top, primary — DOC-03). Small frozen dataclasses local to the module.

### output.domain (pure, Hypothesis-tested)

| Module | API | Spec |
| ------ | --- | ---- |
| `errors.py` | `RecordingError(VultusError)` | REC-05 |
| `annotation.py` | `fps_label(fps: float \| None) -> str` → `"FPS 29.8"` / `"FPS --"` (OUT-05); `person_label(p: PersonObservation) -> str` → `"#7"`; `expression_label(r: ExpressionReading) -> str` → `f"{r.expression.value} {round(r.confidence * 100)}%"`; `track_colour(track_id: int) -> tuple[int, int, int]` = `PALETTE[(track_id − 1) % len(PALETTE)]` (8 BGR colours, distinct) | OUT-03 |
| `fps.py` | `FpsMeter(alpha=0.1)`: `tick(now: float) -> float \| None` — `None` on the first tick; then `fps = 1/dt` for the second, `fps += alpha · (1/dt − fps)` after; `dt ≤ 0` ticks are ignored (keep previous) | OUT-05 |
| `pacing.py` | `display_delay(timestamp, first_timestamp, elapsed) -> float` = `max(0, (timestamp − first_timestamp) − elapsed)` seconds | OUT-04 |
| `recording.py` | `RECORDING_FPS = 30.0`; `frames_due(timestamp, first_timestamp, fps, written) -> int` = `max(0, floor((timestamp − first_timestamp) · fps + 1e-6) + 1 − written)`; `fourcc_for(path: PurePath) -> str \| None` → `"mp4v"` (`.mp4`), `"MJPG"` (`.avi`), case-insensitive, else `None` | REC-02, REC-03 |
| `keys.py` | `signal_for_key(key: int) -> SinkSignal` — `key & 0xFF ∈ {q, Q, Esc(27)}` → `STOP`; `-1` and everything else → `CONTINUE` | OUT-02 |
| `layout.py` | `fit_within(width, height, max_width, max_height) -> tuple[int, int]` — scale down keeping aspect ratio, never up | window initial size |

The `1e-6` in `frames_due` absorbs float error of `i / fps` timestamps (e.g. `(29/30)·30 = 28.999…`), so a
30 FPS source records each frame exactly once.

### output.adapters (covered)

- `FrameAnnotator` (`annotate.py`) — owns a reusable canvas (reallocated only when the frame size changes,
  NFR-03): `annotate(frame, analysis) -> NDArray[np.uint8]` = `np.copyto(canvas, frame.image)` then draws every
  person box + `person_label`, face box, `expression_label` in `track_colour`; the frame's own array is never
  mutated (AD-012). `draw_fps(canvas, fps: float | None)` writes `FPS 29.8` / `FPS --` top-left. The returned
  canvas is valid until the next `annotate` call.
- `VideoFileSink(path: Path, *, fps=RECORDING_FPS)` (`video.py`) — fourcc from `fourcc_for` (`None` → `RecordingError`);
  writer opened lazily on the first `show()` with that frame's size (`isOpened()` false → `RecordingError`);
  writes the annotated canvas `frames_due(...)` times; size mismatch → `RecordingError`. Always returns `CONTINUE`.
  `close()` releases once (idempotent); a sink closed before any frame writes no file.

### output.adapters.hardware (coverage omit, `heavy` tests)

- `capture_exclusion.py` (ctypes, Windows only):
  - `exclusion_support() -> str | None` — `None` when supported; else reason (`"not Windows"`,
    `"needs Windows 10 2004 (build 19041)+"`).
  - `exclude_from_capture(title: str) -> str | None` — `EnumWindows` → top-level window whose PID is
    `os.getpid()` and text is `title` → `SetWindowDisplayAffinity(hwnd, 0x11)`; returns `None` on success or the
    failure reason (`"window not found"`, `"SetWindowDisplayAffinity failed: <winerror>"`, or the support reason).
  - `display_affinity(title) -> int | None` — read-back for the heavy test.
- `LiveWindow(*, title="Vultus", exclude_from_capture=False, paced=False, clock=time.perf_counter)` (`window.py`):
  - first `show()`: `namedWindow(WINDOW_NORMAL | WINDOW_KEEPRATIO)`, `resizeWindow(fit_within(w, h, 1280, 720))`,
    `imshow`, `waitKey(1)`; then, if `exclude_from_capture`, `exclude_from_capture(title)`; a reason → one
    `logging.warning` (EXC-01/02/03).
  - every `show()`: annotate → if `paced`, `waitKey(ms(display_delay))` (keys still honoured) → `draw_fps(meter.tick(clock()))`
    → `imshow` → `waitKey(1)` → `STOP` if `signal_for_key` says so or `WND_PROP_VISIBLE < 1` (OUT-01/02/04).
    Only the CLI's video source is `paced`: pacing a live source against its first frame would make every later
    frame wait for the first frame's extra latency (execution finding; OUT-04 "live sources never wait").
  - `hold() -> None` — loops `waitKey(50)` until a stop key or the window closes (CLI-02); returns at once if never
    shown or if a `show()` already returned `STOP` (the user's `q` on the single image frame is not swallowed).
  - `close()` — `destroyWindow` once; idempotent.

### runtime.application

- `SequentialPipelineRunner(clock=time.perf_counter)` (`sequential.py`) — the M0 fake, promoted unchanged
  (RUN-01/02).
- `empty_analysis(frame: Frame) -> SceneAnalysis` (`analysis.py`) — `SceneAnalysis(frame.index, frame.timestamp, ())`;
  M2 replaces it in the CLI wiring (CLI-01).

### cli

- `run.py` — `run(*, source: SourceKind, path: Path | None, camera: int | None, monitor: int | None,
  record: Path | None, no_window: bool) -> None` (Typer options, `SourceKind(StrEnum)` = webcam/video/image/screen).
  1. Validate (exit 2 via `typer.BadParameter`): option/source mismatch, `--path` required & existing for
     video/image, `--record` suffix (`fourcc_for`) and existing parent.
  2. `with ExitStack()`: open source (factory per kind), `LiveWindow(exclude_from_capture=source is screen)` unless
     `--no-window` (`paced` only for video), `VideoFileSink` if `--record`; each entered via `contextlib.closing`.
  3. `SequentialPipelineRunner().run(source, empty_analysis, frame_sinks=…)`; if image and window → `window.hold()`
     (which returns at once when the user already quit).
  4. Print `frames: {n}  fps: {stats.fps:.1f}`. `VultusError` → message on stderr, exit 1. `KeyboardInterrupt` →
     resources closed by the stack, summary unavailable → `interrupted`, exit 130.
- `doctor.py` — `doctor() -> None` prints `report(PROBES)`; `report(probes: Sequence[tuple[str, Callable[[], str]]]) -> list[str]`
  formats `"{label:<22}{value}"` and turns a raising probe into `error: <message>` (DOC-02). Probes: Python
  (`platform.python_version()`), package versions (`importlib.metadata.version`), `cv2.currentUIFramework()`,
  `openable_cameras()`, `monitors()`, `exclusion_support()`, ONNX Runtime (`importlib.util.find_spec` → import →
  `__version__`, `get_available_providers()`; absent → `not installed`).
- `app.py` — `app.command()(run.run)`, `app.command()(doctor.doctor)`; `main()` configures
  `logging.basicConfig(level=WARNING, format="vlts: %(levelname)s: %(message)s")`.

### Contract test classes (AD-010, TST-01/02)

```python
class FrameSourceContract:
    @pytest.fixture
    def source(self) -> Iterator[FrameSource]: ...  # each subclass overrides; closes on teardown

    max_frames: ClassVar[int] = 10  # live sources are infinite: read at most this many

    def test_frames_are_consecutive_with_non_decreasing_timestamps(self, source): ...  # CAP-01
    def test_exhausted_stays_exhausted(self, source): ...  # finite sources only (live sources skip via flag)
    def test_close_is_idempotent_and_read_after_close_is_none(self, source): ...  # CAP-02
```

Subclasses: `TestListFrameSourceContract`, `TestVideoFileSourceContract` (golden video),
`TestImageFileSourceContract` (golden PNG), `TestWebcamSourceContract` / `TestScreenSourceContract` (`heavy`,
`finite = False`). Same shape for `FrameSinkContract` (`show` returns a `SinkSignal` for a run of golden frames
with empty and populated analyses; `close` twice is fine): `RecordingFrameSink`, `VideoFileSink` (tmp path),
`LiveWindow` (`heavy`).

### Golden data (TST-03) — `tests/golden.py`

`golden_frame(index, width=160, height=120) -> NDArray[np.uint8]`: plain dark background, a red square moving
right 4 px/frame and a green circle moving down 3 px/frame (wrapping), drawn with `cv2`. `write_golden_video(path,
frames=30, fps=30.0)` (`mp4v`), `write_golden_image(path)` (PNG, plus a grayscale and an RGBA variant for CAP-04).
Session-scoped fixtures write them under `tmp_path_factory`. Nothing binary is committed.

---

## Error Handling Strategy

| Scenario | Handling | User impact |
| -------- | -------- | ----------- |
| Option/source mismatch, missing `--path`, bad `--record` suffix/parent | `typer.BadParameter` before anything opens | usage message, exit 2 |
| Path exists but undecodable; camera/monitor unavailable | adapter raises `SourceUnavailableError` | `vlts: error: <reason>`, exit 1 |
| Writer cannot open / frame size changes | `RecordingError` | message, exit 1; resources closed |
| Camera stops mid-run | warning + `None` | run ends normally, summary printed |
| Exclusion unsupported/failed | warning, continue | window visible in capture (tunnel possible) |
| Probe raises in doctor | caught per line | `error: <message>` on that line only |
| Ctrl+C | `ExitStack` closes everything | `interrupted`, exit 130 |
| Any other exception | propagates after `ExitStack` closes resources | traceback (programming error, fail fast) |

---

## Risks & Concerns

| Concern | Location | Impact | Mitigation |
| ------- | -------- | ------ | ---------- |
| OpenCV stubs return `MatLike` unions; pyright strict may flag unknown/partially-unknown types | all cv2 adapters | type gate noise | one narrowing helper `bgr_image` per context boundary (capture `opencv.py`; output canvas is already typed); no `Any`, no blanket ignores — targeted `# pyright: ignore[rule]` with a reason only if a stub is wrong |
| Duplicate runner logic between `tests/fakes.py` and the new runner | `tests/fakes.py:137` | two copies drift | the fake is deleted, tests import the real runner (single source) |
| `opencv-contrib-python` arrives with `rtmlib` in M2 | `pyproject.toml` | two cv2 variants clobber each other | M1 adds only `opencv-python`; M2 excludes contrib via `override-dependencies` (PROJECT risk table) |
| Lane B edits `pyproject.toml`, `uv.lock`, `cli/app.py` in parallel | merge | conflicts | M1 changes there are additive one-liners (`uv add`, two registrations, one rename) |
| Hardware adapters excluded from coverage | `*/adapters/hardware/*` | regressions there unseen by the fast gate | logic pushed into pure domain functions (pacing, keys, FPS, fit, frames_due) that are covered; `heavy` contract tests for the rest |
| Screen frames allocate ~6 MB per grab (1080p BGRA→BGR) | `ScreenSource.read` | GC churn | accepted (AD-012 ownership forbids reusing a handed-out buffer); spike shows 54 FPS; R1 measures |
| Video paths with non-ASCII characters | `VideoFileSource` | `cv2.VideoCapture` may fail to open | reported as `SourceUnavailableError` naming the path; images use `np.fromfile` + `imdecode` so they are safe |
| Unicode/HiDPI window placement | `LiveWindow` | wrong initial size on scaled displays | window is `WINDOW_NORMAL` (user-resizable); exclusion is by HWND so DPI does not matter |

---

## Tech Decisions

| Decision | Choice | Rationale |
| -------- | ------ | --------- |
| HWND lookup | `EnumWindows` + own PID + exact title (not bare `FindWindowW`) | never touches another process's window with the same title |
| Exclusion scope | only when `--source screen` | keeps Vultus recordable by other tools otherwise |
| Webcam backend | `CAP_MSMF` | spike: 3× faster first frame; latest-frame behaviour (NFR-02) |
| Annotation | each sink owns a `FrameAnnotator` with a reused canvas | the frame's array is never mutated (AD-012); no per-frame allocation (NFR-03); window and recorder stay independent |
| Recording timeline | constant 30 FPS with `frames_due` resampling | recordings play back at real speed regardless of processing rate |
| Video-file pacing | in the window (`display_delay`), not in the source | sources stay deterministic; headless runs go full speed |
| Still-image hold | `LiveWindow.hold()` called by the CLI | port stays generic; the composition root owns "what happens after the run" |
| Runner | promote the M0 fake to `runtime.application` | it already satisfies RUN-01/02; one copy |
| `--no-window` | added | fast-gate e2e test of `vlts run`; headless recording (flagged deviation) |
| Doctor probes | functions returning display strings; formatting/failure isolation in `cli/doctor.py` | DOC-02 tested without hardware; probes themselves are hardware adapters |

### Added after verification (multi-monitor, project master's request)

| Item | Where | Evidence |
| ---- | ----- | -------- |
| Default monitor = primary (CAP-07) | `capture/domain/monitors.py`, `ScreenSource(None)`, `cli/run.py` passes `None` | `tests/capture/test_monitors.py`, heavy `test_live_sources.py`, `test_cli_run.py` |
| Doctor primary flag (DOC-03) | `probe.MonitorInfo.primary`, `doctor.monitors_status` | `tests/test_cli_doctor.py` (fast + heavy) |
| Exclusion on every monitor, incl. drag (EXC-04) | no code change: affinity is per window handle | heavy `tests/output/test_multi_monitor.py` |
| DPI scaling | documented only: the owner's two screens run at 100 % | — |
| Hung tests fail | `pytest-timeout` (dev, MIT), `timeout = "60"` in `pytest.toml` | verification iteration 3 |
