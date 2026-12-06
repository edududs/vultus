# M1 — Capture & Display Specification

**Brief**: `brief.md` (project-master constraints, binding) · **Requirements**: FR-01, FR-02, FR-03, FR-11,
NFR-01, NFR-02, NFR-04, NFR-08

## Problem Statement

M0 delivered contracts but nothing that touches a pixel. Every later milestone (M2 detection, M3 tracking,
M4 faces, M6 expressions) needs real frames flowing from a webcam, a video, an image or the screen,
through an analysis step, into a window the user can watch and optionally a recorded video. When the
screen is the source, the Vultus window must not capture itself (mirror tunnel).

## Goals

- [ ] `vlts run --source webcam|video|image|screen` shows a live annotated window with FPS; `--record` writes the annotated video.
- [ ] With `--source screen`, the Vultus window is invisible to the capture on Windows 11 (proven by the spike, see Assumptions).
- [ ] `vlts doctor` reports Python, library versions, openable cameras, monitors and ONNX Runtime providers.
- [ ] `FrameSource` and `FrameSink` each have one contract test class run against the fakes and the real adapters.
- [ ] `uv run poe check` exits 0 and `uv run poe coverage` stays ≥ 87 %.

## Out of Scope

| Feature | Reason |
| ------- | ------ |
| Region screen capture (`--region`) | R2 |
| Any detection / tracking / face / expression drawing beyond what `SceneAnalysis` already carries | M2–M6 fill `SceneAnalysis`; M1 renders whatever it holds |
| Threaded / multi-process capture | AD-007: sequential MVP; threads only after profiling (R1) |
| Per-stage timings, `vlts bench` | NFR-09 P2 / R1 |
| JSONL event export (`EventSink` adapter) | M6 (FR-09) |
| Camera resolution / FPS flags | 1280×720 requested by default (NFR-01); flags only if a user needs them |
| Audio in recordings | Not a Vultus concern |
| Buffer reuse for screen frames | `Frame` owns its array (AD-012); per-frame allocation accepted until R1 measures it |

---

## Assumptions & Open Questions

| Assumption / decision | Chosen default | Rationale | Confirmed? |
| --------------------- | -------------- | --------- | ---------- |
| **Spike — capture exclusion** | `FindWindowW(None, title)` on a `cv2.namedWindow` (Win32 HighGUI, class `Main HighGUI class`) returns the top-level HWND; `SetWindowDisplayAffinity(hwnd, 0x11)` returns success, `GetWindowDisplayAffinity` reads `0x11`, and an `mss` grab over the window then shows the desktop behind it (magenta → background) instead of the window. Affinity survives later `imshow` calls. | Spike run 2026-12-05 on Windows 11 build 26300, opencv-python 5.1.0, mss 10.2.0 | y (spike) |
| **Spike — webcam backend** | `CAP_MSMF`: open 0.34 s, first 720p frame 0.88 s; `CAP_DSHOW`: open ~1.0 s, first frame 2.1–2.6 s. Both ~30 FPS at 1280×720. Neither honours `CAP_PROP_BUFFERSIZE`; after a 0.5 s stall MSMF returns a fresh frame, DSHOW one buffered (stale) frame. → **MSMF** | Faster open + latest-frame behaviour (NFR-02) | y (spike) |
| Exclusion only for `--source screen` | Window applies the affinity only when the source is the screen | Exclusion everywhere would stop users recording the Vultus window (e.g. the R7 demo GIF) | n |
| Exclusion failure | Warn (log) and keep running, never abort | NFR-08 graceful degradation; a visible tunnel beats no tool | n |
| Video-file timestamps | `index / fps` from the container's nominal FPS; when that FPS is missing or not finite > 0, 30 FPS is assumed | Deterministic (golden tests); `CAP_PROP_POS_MSEC` is unreliable across containers | n |
| Video-file pacing | Every frame is processed in order (no frame dropped); the **window** paces display so playback is never faster than the timestamps. Without a window (`--no-window`) frames run as fast as possible | A file is not live: NFR-02 "latest frame" applies to live sources; M6 timelines need every frame | n |
| Live-source timestamps | Seconds since the source opened, from a monotonic clock | Matches the M0 `Frame` contract | n |
| Still image after display | Image is served once (`read()` then `None`); `vlts run` then keeps the window open on the last frame until the user quits | Brief | y (brief) |
| Video end | The window closes when the video ends (no hold) | Natural playback end; only still images hold | n |
| Recording frame rate | Recorded at a constant 30 FPS; each frame is written as many times as its timestamp requires (duplicates fill gaps, frames sharing a slot are dropped) | Playback speed of a recording matches real time even when processing runs below 30 FPS | n |
| Recording format | `.mp4` → `mp4v`, `.avi` → `MJPG`; other suffixes rejected | Codecs shipped by the opencv-python wheel; spike wrote and read back `mp4v` | n |
| Recording overwrites | An existing file at `--record PATH` is overwritten | The user named the path explicitly (same as `--record` in ffmpeg-style tools) | n |
| What the recording shows | The analysis annotations; the FPS overlay is drawn only in the window | FPS is a live-monitoring aid; recordings are output | n |
| Option/source mismatch | `--path` only with video/image (required there); `--camera` only with webcam; `--monitor` only with screen; any mismatch is a usage error (exit 2) | One interpretation per command line | n |
| `--no-window` | Added: run without opening a window (record and/or just measure FPS) | Lets the CLI end-to-end test run in the fast gate (no display) and enables headless recording. **Deviation from the brief's CLI list — flagged at checkpoint 1** | n |
| Monitor numbering | `--monitor N` uses mss numbering: `1..n` are physical monitors; `0` (all monitors combined) is accepted too. Default: the **primary** monitor (amended: mss's `1` is not always the primary — on the owner's machine `1` is the left, non-primary screen) | Matches what `vlts doctor` lists | y (project master) |
| DPI scaling | Not tested: both of the owner's screens run at 100 %. By design the screen source creates `mss` (which makes the process DPI-aware) before the window exists, and the exclusion is per window handle, so the window's position and monitor do not matter | Hardware at hand | y (project master) |
| Camera probing in doctor | Indices `0, 1, …` opened in turn until the first failure, at most 5 | Indices are contiguous in practice; bounds probe time | n |
| `doctor` exit code | Always 0: it is a report, not a gate | No hard requirement in FR-11 is "pass/fail" | n |
| Ctrl+C during `run` | Resources closed, run summary printed, exit 130 | Conventional SIGINT exit; no leaked camera handle | n |
| Port refinement | `FrameSource.read()` after `close()` returns `None` (added to the docstring contract) | Makes post-close behaviour testable in the contract class; additive | n |

**Open questions:** none — all resolved or logged above.

---

## User Stories

### P1: Watch a source in an annotated window ⭐ MVP

**User Story**: As a Vultus user, I want `vlts run --source …` to show the frames of my webcam, a video, an image
or my screen in a window with FPS, so that I can see what Vultus sees.

**Acceptance Criteria** (CAP = capture adapters, OUT = output, RUN = runner, CLI = command line):

1. **CAP-01** WHEN a `FrameSource` adapter is read THEN every frame SHALL be a valid `Frame` (BGR `uint8` H×W×3), with indices `0, 1, 2, …` (consecutive) and non-decreasing timestamps.
2. **CAP-02** WHEN `close()` has been called THEN `close()` again SHALL be a no-op and `read()` SHALL return `None`.
3. **CAP-03** WHEN `--source video --path P` is read THEN the source SHALL return every decodable frame of P in order, with `timestamp = index / fps` (30 when the nominal FPS is missing/invalid), then `None` forever.
4. **CAP-04** WHEN `--source image --path P` is read THEN the first `read()` SHALL return the image as frame 0 at timestamp 0.0 and every later `read()` SHALL return `None`; grayscale and alpha images SHALL be converted to BGR.
5. **CAP-05** WHEN `--source webcam [--camera N]` (default 0) is opened THEN it SHALL use the MSMF backend, request 1280×720, and each `read()` SHALL return the camera's most recent frame with timestamp = seconds since open (monotonic).
6. **CAP-06** WHEN `--source screen [--monitor N]` (default: the primary monitor, CAP-07) is read THEN each frame SHALL be a BGR grab of the whole monitor N, timestamp = seconds since open (monotonic).
7. **CAP-07** *(added after verification, multi-monitor)* WHEN `--source screen` is given without `--monitor` THEN the source SHALL capture the primary monitor: the physical monitor flagged primary, or monitor 1 when none is flagged. `--monitor 0` captures all monitors combined, and the window's first size fits that wide frame into 1280×720 (e.g. 3840×1080 → 1280×360).
7. **OUT-01** WHEN the live window shows a frame THEN it SHALL display the frame with every annotation of its `SceneAnalysis` and an FPS overlay.
8. **OUT-02** WHEN the user presses `q`, `Q` or `Esc`, or closes the window THEN `show()` SHALL return `STOP`; otherwise `CONTINUE`.
9. **OUT-03** WHEN a frame's `SceneAnalysis` has people THEN the renderer SHALL draw, per person: the person box and label `#<track_id>`; if a face is present, the face box; if an expression reading is present, `<expression> <round(confidence × 100)>%` (e.g. `happy 87%`). Each track id SHALL map to a stable colour.
10. **OUT-04** WHEN frames arrive faster than their timestamps THEN the window SHALL wait so that the displayed time never runs ahead of `timestamp − first timestamp` (live sources never wait).
11. **OUT-05** WHEN the FPS overlay is computed THEN it SHALL be an exponential moving average of the instantaneous rate between consecutive `show()` calls (smoothing factor 0.1); before the second frame it SHALL read `FPS --`.
12. **RUN-01** WHEN `SequentialPipelineRunner.run` executes THEN it SHALL read one frame, analyse it, emit it to every event sink, show it on every frame sink, and only then read the next frame; no frame is queued (NFR-02).
13. **RUN-02** WHEN the source returns `None` or any frame sink returns `STOP` THEN the run SHALL end after that frame and return `RunStats(frames processed, wall-clock duration)`; every frame sink SHALL still have received that last frame; the runner SHALL NOT close the source or sinks.
14. **CLI-01** WHEN `vlts run --source S` is invoked with valid options THEN it SHALL open the source, the window (unless `--no-window`) and the recorder (if `--record`), run the pipeline with an analysis that returns an empty `SceneAnalysis` for the frame (same index and timestamp), close everything it opened, print `frames: <n>  fps: <x.x>` and exit 0.
15. **CLI-02** WHEN `--source image` ends because the image was served THEN `vlts run` SHALL keep the window showing the last frame until the user quits (`q`/`Esc`/close) — unless `--no-window`.

**Independent Test**: `vlts run --source video --path <golden.mp4> --no-window` exits 0 printing the frame count of the golden video; `vlts run --source webcam` shows the camera with an FPS overlay and `q` quits.

---

### P1: Screen capture without a mirror tunnel ⭐ MVP

**User Story**: As a user capturing my screen, I want the Vultus window left out of the capture so that the frames show my screen, not Vultus showing itself recursively.

**Acceptance Criteria** (EXC):

1. **EXC-01** WHEN `vlts run --source screen` opens the window on Windows (10 2004+) THEN the window SHALL have display affinity `WDA_EXCLUDEFROMCAPTURE` (0x11), looked up by its unique title.
2. **EXC-02** WHEN the platform is not Windows, the HWND is not found, or `SetWindowDisplayAffinity` fails THEN the window SHALL log one warning naming the reason and keep running.
3. **EXC-03** WHEN the source is not the screen THEN no display affinity SHALL be set.
4. **EXC-04** *(added after verification, multi-monitor)* WHEN the excluded window sits on the captured physical monitor — placed there, or dragged there from another monitor after it opened — THEN the screen frames of that monitor SHALL not show it, while a non-excluded window at the same place SHALL show (control). Holds for every physical monitor.

**Independent Test**: on Windows, `vlts run --source screen` and drag the Vultus window over the captured monitor — the frames show the desktop behind it, never nested copies. Heavy test: affinity reads back `0x11` and an `mss` grab of the window region differs from the window's content.

---

### P1: Record the annotated video ⭐ MVP

**User Story**: As a user, I want `--record out.mp4` so that I can keep what Vultus showed.

**Acceptance Criteria** (REC):

1. **REC-01** WHEN `--record P` is given THEN the recorder SHALL write the annotated frames (OUT-03 drawing, no FPS overlay) to P at 30 FPS, frame size = first frame's size.
2. **REC-02** WHEN frames arrive with timestamps `t` (measured from the first recorded frame's timestamp `t₀`) THEN after showing a frame with timestamp `t` the file SHALL hold `floor((t − t₀) · 30) + 1` frames (the first frame written once; gaps filled by repeating the previous frame; frames whose slot was already written are skipped).
3. **REC-03** WHEN P's suffix is not `.mp4`/`.avi` (case-insensitive) or P's parent directory cannot be created THEN `vlts run` SHALL exit 2 with a message, before opening any source; a missing parent directory is created (amended with EVT-05).
4. **REC-04** WHEN `--record` is absent THEN Vultus SHALL write no file (NFR-04).
5. **REC-05** WHEN a frame's size differs from the first frame's THEN the recorder SHALL raise `RecordingError` (a `VultusError`); the CLI SHALL report it and exit 1.

**Independent Test**: `vlts run --source video --path golden.mp4 --no-window --record out.mp4` → `out.mp4` decodes to as many frames as the golden video, same size.

---

### P1: Environment report ⭐ MVP

**User Story**: As a user or contributor, I want `vlts doctor` to tell me what Vultus can use on this machine.

**Acceptance Criteria** (DOC):

1. **DOC-01** WHEN `vlts doctor` runs THEN it SHALL print one line per item: Python version, `vultus`, `numpy`, `opencv-python` and `mss` versions, OpenCV GUI backend, openable cameras (index and frame size, or `none`), monitors (number, size, position), screen-capture exclusion (`available` / `unavailable: <reason>`), ONNX Runtime (version and available providers, or `not installed`), and exit 0.
2. **DOC-02** WHEN a probe raises THEN its line SHALL read `error: <message>` and the other lines SHALL still print.
3. **DOC-03** *(added after verification, multi-monitor)* WHEN doctor lists the monitors THEN each SHALL read `<number>: <W>x<H> at (<left>, <top>)`, with ` primary` appended to the primary one, e.g. `1: 1920x1080 at (-1920, 0), 2: 1920x1080 at (0, 0) primary`.

**Independent Test**: `vlts doctor` on this machine lists 1 camera, 2 monitors, exclusion available, ONNX Runtime not installed.

---

### P1: Contract test suites & golden video (AD-010)

**Acceptance Criteria** (TST):

1. **TST-01** One `FrameSourceContract` test class SHALL hold CAP-01/CAP-02 properties and be run against `ListFrameSource`, the video source (golden video), the image source (generated PNG), and — marked `heavy` — webcam and screen.
2. **TST-02** One `FrameSinkContract` test class (show returns a `SinkSignal`, `close` idempotent) SHALL run against `RecordingFrameSink` and the video recorder, and — marked `heavy` — the live window.
3. **TST-03** The golden video SHALL be generated by a test helper (moving coloured shapes on a plain background, deterministic, no people), written to a pytest temp dir; no video/image binary is committed.

---

## Edge Cases

- WHEN `--path` does not exist or cannot be decoded THEN `vlts run` SHALL exit 2 (missing file, usage error) or 1 (`SourceUnavailableError`: exists but not decodable) with a message naming the path.
- WHEN the camera index cannot be opened THEN `vlts run` SHALL exit 1 with `camera N could not be opened`.
- WHEN `--monitor N` is greater than `n` THEN `vlts run` SHALL exit 1 naming the available monitors; a negative
  `--monitor` or `--camera` is a usage error (exit 2). *(Amended after verification: Typer rejects negatives before
  any device opens.)*
- WHEN a live camera stops delivering frames (unplugged) THEN the webcam source SHALL log a warning and return `None` (run ends normally).
- WHEN the video has zero decodable frames THEN the run SHALL process 0 frames, print `frames: 0  fps: 0.0` and exit 0.
- WHEN an exception escapes the run THEN every opened resource SHALL still be closed (composition root owns lifetimes).
- WHEN `--no-window` is given with `--source image` THEN the run SHALL process 1 frame and exit without waiting.

---

## Implicit-requirement dimensions sweep

| Dimension | Resolution |
| --------- | ---------- |
| Input validation & bounds | CLI option/source mismatch (exit 2), path existence, record suffix/parent, monitor range, camera index |
| Failure / partial-failure | Source unavailable (exit 1), camera unplugged mid-run (`None`), exception mid-run → resources closed (ExitStack) |
| Idempotency / retry | `close()` idempotent on every source/sink (contract); no retries (a camera that fails to open fails fast) |
| Auth boundaries & rate limits | N/A because local CLI, no network or users |
| Concurrency / ordering | Sequential runner (AD-007); ordering = RUN-01; no shared state |
| Data lifecycle / expiry | NFR-04: only `--record` writes; temp golden videos live in pytest tmp dirs |
| Observability | FPS overlay (OUT-05), run summary line (CLI-01), warnings via stdlib `logging` (EXC-02, unplugged camera) |
| External-dependency failure | Exclusion unavailable → warn & continue (EXC-02); ONNX Runtime absent → `not installed` (DOC-01) |
| State-transition integrity | Sources: open → reading → exhausted/closed (`None` forever, CAP-02/03/04); sinks: `close()` idempotent |

---

## Requirement Traceability

| Requirement ID | Story | Phase | Status |
| -------------- | ----- | ----- | ------ |
| CAP-01..07 | P1 Watch | Done | Verified |
| OUT-01..05 | P1 Watch | Done | Verified |
| RUN-01..02 | P1 Watch | Done | Verified |
| CLI-01..02 | P1 Watch | Done | Verified |
| EXC-01..04 | P1 Screen exclusion | Done | Verified |
| REC-01..05 | P1 Record | Done | Verified |
| DOC-01..03 | P1 Doctor | Done | Verified |
| TST-01..03 | P1 Contracts | Done | Verified |

**Coverage:** 31 total (28 + CAP-07, EXC-04, DOC-03 added after verification), mapped in `tasks.md`.

---

## Success Criteria

- [ ] `uv run poe check` exits 0; `uv run poe coverage` ≥ 87 %.
- [ ] Webcam opens and shows its first frame in < 2 s on the owner's laptop (spike: 0.88 s).
- [ ] Empty-analysis webcam run sustains ≥ 25 FPS at 1280×720 (the camera's own rate is ~30; NFR-01 headroom).
- [ ] Screen capture shows no mirror tunnel on Windows 11.
