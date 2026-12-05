# M1 — Capture & Display Tasks

## Execution Protocol (MANDATORY -- do not skip)

Implement these tasks with the `tlc-spec-driven` skill: **activate it by name and follow its Execute flow and
Critical Rules.** Do not search for skill files by filesystem path. The skill is the source of truth for the full
flow (per-task cycle, sub-agent delegation, adequacy review, Verifier, discrimination sensor).

**If the skill cannot be activated, STOP and tell the user — do not proceed without it.**

---

**Design**: `.specs/features/m1-capture/design.md`
**Status**: Verified — PASS (validation.md). Done (T1–T8 b192e68..4efdc9d; verification fixes 2712ed6, 2390d33, 0499627, 93716af; T9–T11 8ba6010, 5ed09db, 7ba4b97)

---

## Test Coverage Matrix

> Generated from codebase, project guidelines, and spec. Guidelines found: `AGENTS.md` (Hypothesis first, fakes
> in `tests/fakes.py`, no mocks, `heavy` marker), `.specs/STATE.md` AD-010, `pytest.toml`, `.coveragerc`,
> `poe_tasks.toml` (coverage ≥ 87 %, hardware omitted).

| Code Layer | Required Test Type | Coverage Expectation | Location Pattern | Run Command |
| ---------- | ------------------ | -------------------- | ---------------- | ----------- |
| `*/domain/` pure functions & types | unit (Hypothesis properties first) | every branch; 1:1 to spec ACs; every listed edge case | `tests/<ctx>/test_<module>.py` | `uv run poe test` |
| `runtime/application` | unit with fakes | RUN-01/02 incl. STOP-on-last, empty source, sink order | `tests/runtime/test_*.py` | `uv run poe test` |
| `*/adapters/` (non-hardware: video, image, annotate, video sink) | integration on generated golden files + contract class | happy + every listed error path | `tests/<ctx>/test_*.py` | `uv run poe test` |
| `*/adapters/hardware/` | contract class / behaviour, `@pytest.mark.heavy` | contract properties + spike assertions (affinity 0x11, grab differs) | `tests/<ctx>/test_*.py` | `uv run pytest -m heavy` |
| `cli/` | e2e through `main()` / Typer runner, headless (`--no-window`) | every exit code path (0/1/2), summary line, recording | `tests/test_cli_*.py` | `uv run poe test` |
| config (`pyproject.toml`) | none | build gate only | — | `uv run poe check` |

## Gate Check Commands

| Gate Level | When to Use | Command |
| ---------- | ----------- | ------- |
| Quick | every task | `uv run poe check` |
| Full | tasks touching hardware adapters (T2, T5, T8) | `uv run poe check` + `uv run pytest -m heavy <task test files>` (needs camera + display) |
| Build | after the last task | `uv run poe check` + `uv run poe coverage` (≥ 87 %) + `uv run pytest -m heavy` |

---

## Execution Plan

### Phase 1: Capture

```
T1 → T2
```

### Phase 2: Output

```
T3 → T4 → T5
```

### Phase 3: Runtime & CLI

```
T6 → T7 → T8
```

T2 depends on T1; T4 on T3; T5 on T4; T7 on T1, T4, T5, T6; T8 on T2, T5.

---

## Task Breakdown

### T1: File sources, golden data and the `FrameSource` contract

**What**: add `opencv-python` + `mss`; `capture.domain` (`SourceUnavailableError`, `video_timestamp`);
`capture/adapters/{opencv,video,image}.py`; `tests/golden.py`; `FrameSourceContract` run against
`ListFrameSource`, `VideoFileSource`, `ImageFileSource`; `FrameSource.read` docstring: `None` after `close()`.
**Where**: `pyproject.toml`, `uv.lock`, `src/vultus/capture/**`, `tests/golden.py`, `tests/capture/**`
**Depends on**: None
**Reuses**: `Frame`, `VultusError`, `ListFrameSource`
**Requirement**: CAP-01, CAP-02, CAP-03, CAP-04, TST-01 (fast part), TST-03

**Done when**:
- [ ] `video_timestamp` properties: `= index / fps` for finite fps > 0; fallback 30 for 0, negative, NaN, inf
- [ ] contract class passes for the three sources; video yields exactly the golden frame count, then `None` ×3
- [ ] image: frame 0 at 0.0, then `None`; gray and RGBA PNG decode to H×W×3
- [ ] missing/undecodable video and image → `SourceUnavailableError` naming the path
- [ ] `uv run poe check` exits 0

**Tests**: unit + integration · **Gate**: quick
**Commit**: `feat(capture): add video and image frame sources with a FrameSource contract`

---

### T2: Live sources — webcam (MSMF) and screen (mss)

**What**: `capture/adapters/hardware/{webcam,screen}.py` with injected clock; `heavy` contract subclasses.
**Where**: `src/vultus/capture/adapters/hardware/`, `tests/capture/test_frame_source_contract.py`
**Depends on**: T1
**Reuses**: `opencv.bgr_image`, `FrameSourceContract`
**Requirement**: CAP-05, CAP-06, TST-01 (heavy part)

**Done when**:
- [ ] heavy webcam + screen contract subclasses pass on this machine (frames 1280×720 webcam; monitor size screen)
- [ ] invalid camera index / monitor → `SourceUnavailableError` (heavy test for monitor out of range)
- [ ] unplugged camera path: warning + `None` (code review; not automatable)
- [ ] `uv run poe check` exits 0; `uv run pytest -m heavy tests/capture` exits 0

**Tests**: contract (heavy) · **Gate**: full
**Commit**: `feat(capture): add webcam and screen frame sources`

---

### T3: Output domain — labels, colours, FPS, pacing, recording timeline, keys, layout

**What**: `output/domain/{errors,annotation,fps,pacing,recording,keys,layout}.py` as specified in design.
**Where**: `src/vultus/output/domain/`, `tests/output/`
**Depends on**: None (phase order: after T2)
**Reuses**: `SinkSignal`, `PersonObservation`, `ExpressionReading`, `VultusError`
**Requirement**: OUT-02 (key mapping), OUT-03 (labels/colour), OUT-04, OUT-05, REC-02, REC-03 (suffix)

**Done when**:
- [ ] Hypothesis: `display_delay ≥ 0` and `= max(0, Δt − elapsed)`; `frames_due` cumulative writes after each frame = `floor((t−t₀)·30)+1` for monotone timestamps incl. `i/30` and `i/25` sequences; `fit_within` never upscales, keeps aspect within 1 px, fits the box; `track_colour` stable and periodic in 8
- [ ] `FpsMeter`: first tick `None`, second `1/dt`, EMA α=0.1 after, `dt ≤ 0` ignored
- [ ] `expression_label(happy, 0.874)` = `"happy 87%"`; `person_label` = `"#7"`; `signal_for_key` for q/Q/Esc/-1/others (incl. high bits set)
- [ ] `fourcc_for`: `.mp4`/`.MP4` → `mp4v`, `.avi` → `MJPG`, `.mkv`/none → `None`
- [ ] `uv run poe check` exits 0

**Tests**: unit (Hypothesis) · **Gate**: quick
**Commit**: `feat(output): add annotation, fps, pacing and recording rules`

---

### T4: Annotator, video recorder and the `FrameSink` contract

**What**: `output/adapters/{annotate,video}.py`; `FrameSinkContract` run against `RecordingFrameSink` and
`VideoFileSink`.
**Where**: `src/vultus/output/adapters/`, `tests/output/`
**Depends on**: T3 (uses `tests/golden.py` from T1)
**Reuses**: output domain (T3), golden frames
**Requirement**: OUT-03 (drawing), REC-01, REC-02, REC-05, TST-02 (fast part)

**Done when**:
- [ ] annotate: frame's array unchanged after annotation; empty analysis → canvas equals the frame; a person/face/expression analysis changes pixels inside the boxes' outlines in `track_colour`; canvas reused (same object) across same-size frames
- [ ] recorder: golden 30-frame run at `i/30` → file decodes to 30 frames of the golden size; timestamps `0, 0.1` → 4 frames; size change → `RecordingError`; closed before any frame → no file; `close()` twice fine
- [ ] `uv run poe check` exits 0

**Tests**: integration + contract · **Gate**: quick
**Commit**: `feat(output): add frame annotator and video recorder`

---

### T5: Live window with FPS overlay and screen-capture exclusion

**What**: `output/adapters/hardware/{capture_exclusion,window}.py`; `heavy` window contract + exclusion tests.
**Where**: `src/vultus/output/adapters/hardware/`, `tests/output/test_window.py`
**Depends on**: T4
**Reuses**: `FrameAnnotator`, `FpsMeter`, `display_delay`, `signal_for_key`, `fit_within`
**Requirement**: OUT-01, OUT-02, OUT-04, EXC-01, EXC-02, EXC-03, TST-02 (heavy part)

**Done when**:
- [ ] heavy: window contract passes; with `exclude_from_capture=True`, `display_affinity(title) == 0x11` and an `mss` grab of the window's client rect differs from the shown frame; with `False`, affinity is `0`
- [ ] heavy: video timestamps 0.0 and 0.2 → second `show` returns after ≥ 0.18 s (pacing)
- [ ] `exclude_from_capture` returns a reason (not raises) when the window does not exist
- [ ] `uv run poe check` exits 0; `uv run pytest -m heavy tests/output` exits 0

**Tests**: contract/behaviour (heavy) · **Gate**: full
**Commit**: `feat(output): add live window with fps overlay and capture exclusion`

---

### T6: Sequential pipeline runner and empty analysis

**What**: promote `SequentialPipelineRunner` from `tests/fakes.py` to `runtime/application/sequential.py`;
`runtime/application/analysis.py` `empty_analysis`; repoint `test_port_conformance.py` / `test_smoke.py`.
**Where**: `src/vultus/runtime/application/`, `tests/runtime/test_sequential_runner.py`, `tests/fakes.py`
**Depends on**: None (phase order: after T5)
**Reuses**: the M0 fake verbatim
**Requirement**: RUN-01, RUN-02

**Done when**:
- [ ] order log (source read / event emit / sink show interleaving) proves read-analyse-deliver per frame, no read-ahead
- [ ] STOP from any sink ends the run after that frame; every sink got that frame; `frames` counts it
- [ ] empty source → `RunStats(0, …)`; duration = clock delta (fake clock); runner closes nothing
- [ ] `empty_analysis` keeps index/timestamp, no people (Hypothesis over frames)
- [ ] `uv run poe check` exits 0 (M0 tests still pass against the real runner)

**Tests**: unit · **Gate**: quick
**Commit**: `feat(runtime): add the sequential pipeline runner`

---

### T7: `vlts run`

**What**: `cli/run.py` (options, validation, composition with `ExitStack`, image hold, summary, exit codes);
register in `cli/app.py`; `del version` carry-over; logging setup in `main()`.
**Where**: `src/vultus/cli/{run.py,app.py}`, `tests/test_cli_run.py`
**Depends on**: T1, T4, T5, T6
**Requirement**: CLI-01, CLI-02, REC-03, REC-04, edge cases

**Done when**:
- [ ] e2e (`--no-window`): golden video → exit 0, `frames: 30  fps: …`; with `--record out.mp4` → 30-frame file; image → `frames: 1`; zero-frame video → `frames: 0  fps: 0.0`
- [ ] exit 2: `--path` with webcam/screen, `--camera` with video, `--monitor` with webcam, missing `--path`, missing file, `.mkv` record, missing record parent — and no file written in any of them
- [ ] exit 1: undecodable video file (`SourceUnavailableError`) with message naming the path
- [ ] without `--record`, the tmp dir gains no file (REC-04)
- [ ] heavy: `vlts run --source image` with window → hold verified manually at checkpoint (documented in validation)
- [ ] `uv run poe check` exits 0

**Tests**: e2e · **Gate**: quick
**Commit**: `feat(cli): add vlts run`

---

### T8: `vlts doctor`

**What**: `capture/adapters/hardware/probe.py`; `cli/doctor.py` (`report`, probes, command); register in `app.py`.
**Where**: `src/vultus/capture/adapters/hardware/probe.py`, `src/vultus/cli/{doctor.py,app.py}`, `tests/test_cli_doctor.py`
**Depends on**: T2, T5
**Requirement**: DOC-01, DOC-02

**Done when**:
- [ ] `report` with fake probes: one line per probe, label-aligned; a raising probe → `error: <msg>`, others intact
- [ ] ONNX Runtime probe → `not installed` in this env (fast test)
- [ ] heavy: `vlts doctor` exits 0 and prints every DOC-01 label; on this machine ≥ 1 camera and 2 monitors
- [ ] `uv run poe check` exits 0; `uv run poe coverage` ≥ 87 %

**Tests**: unit + e2e (heavy) · **Gate**: build
**Commit**: `feat(cli): add vlts doctor`

---

### T9: Default to the primary monitor

**What**: `capture.domain.default_monitor(primary_flags) -> int` (pure); `ScreenSource(monitor: int | None = None)` uses it;
`vlts run --source screen` without `--monitor` passes `None`; help text.
**Where**: `src/vultus/capture/domain/`, `src/vultus/capture/adapters/hardware/screen.py`, `src/vultus/cli/run.py`, tests
**Depends on**: T2, T7 · **Requirement**: CAP-07

**Done when**:
- [ ] Hypothesis: `default_monitor` = 1-based position of the first `True`, 1 when none (an empty list also gives 1; the adapter's range check then reports no monitor)
- [ ] heavy: `ScreenSource()` frames have the primary monitor's size; on this machine it is monitor 2
- [ ] fast: `vlts run --source screen` (stand-in source) is built with `None`
- [ ] `uv run poe check` exits 0

**Tests**: unit + heavy · **Gate**: full · **Commit**: `feat(capture): default the screen source to the primary monitor`

---

### T10: Doctor flags the primary monitor

**What**: `MonitorInfo.primary`; `monitors_status` appends ` primary`.
**Where**: `src/vultus/capture/adapters/hardware/probe.py`, `src/vultus/cli/doctor.py`, `tests/test_cli_doctor.py`
**Depends on**: T8 · **Requirement**: DOC-03

**Done when**:
- [ ] fast: exact line for two monitors with the second primary; heavy: exactly one monitor of this machine reads `primary`
- [ ] `uv run poe check` exits 0

**Tests**: unit + heavy · **Gate**: full · **Commit**: `feat(cli): flag the primary monitor in vlts doctor`

---

### T11: Exclusion on every monitor

**What**: heavy tests only: for each physical monitor, the excluded window placed on it (and dragged onto it from the
other monitor) is absent from that monitor's `ScreenSource` frames; a non-excluded control window is present.
**Where**: `tests/output/test_multi_monitor.py`
**Depends on**: T5, T9 · **Requirement**: EXC-04

**Done when**:
- [ ] heavy tests pass for monitors 1 and 2 of this machine; the control proves the window really is in the grabbed area
- [ ] `uv run poe check` exits 0

**Tests**: heavy · **Gate**: full · **Commit**: `test(output): prove capture exclusion on every monitor`

---

## Phase Execution Map

```
Phase 1:  T1 ──→ T2
Phase 2:  T3 ──→ T4 ──→ T5
Phase 3:  T6 ──→ T7 ──→ T8
Phase 4:  T9 ──→ T10 ──→ T11   (multi-monitor, added after verification at the project master's request)
```

8 tasks → one batch → executed inline by the milestone master; a fresh Verifier sub-agent runs after T8.

---

## Task Granularity Check

| Task | Scope | Status |
| ---- | ----- | ------ |
| T1 | 2 file sources + their contract + golden helper (one cohesive capture slice; deps ride along) | ⚠️ cohesive |
| T2 | 2 live sources, same shape | ✅ |
| T3 | pure output rules, 7 tiny modules, one concern (output policy) | ⚠️ cohesive |
| T4 | annotator + recorder (recorder is the annotator's first consumer) | ✅ |
| T5 | window + its exclusion helper | ✅ |
| T6 | runner + trivial analysis | ✅ |
| T7 | one command | ✅ |
| T8 | one command + its probes | ✅ |

## Diagram-Definition Cross-Check

| Task | Depends On (body) | Diagram | Status |
| ---- | ----------------- | ------- | ------ |
| T1 | — | — | ✅ |
| T2 | T1 | T1 → T2 | ✅ |
| T3 | — | phase 2 start | ✅ |
| T4 | T3 | T3 → T4 | ✅ |
| T5 | T4 | T4 → T5 | ✅ |
| T6 | — | phase 3 start | ✅ |
| T7 | T1, T4, T5, T6 | T6 → T7 + earlier phases | ✅ |
| T8 | T2, T5 | earlier phases (T7 → T8 is order only, `app.py` touched by both) | ✅ |

## Test Co-location Validation

| Task | Layer | Matrix requires | Task says | Status |
| ---- | ----- | --------------- | --------- | ------ |
| T1 | domain + adapters | unit + integration | unit + integration | ✅ |
| T2 | hardware adapters | heavy contract | contract (heavy) | ✅ |
| T3 | domain | unit (Hypothesis) | unit (Hypothesis) | ✅ |
| T4 | adapters | integration + contract | integration + contract | ✅ |
| T5 | hardware adapters | heavy | heavy | ✅ |
| T6 | application | unit | unit | ✅ |
| T7 | cli | e2e | e2e | ✅ |
| T8 | cli + hardware probe | e2e (+ heavy) | unit + e2e (heavy) | ✅ |

## Requirement Coverage

| Req | Task(s) |
| --- | ------- |
| CAP-01, CAP-02 | T1, T2 |
| CAP-03, CAP-04 | T1 |
| CAP-05, CAP-06 | T2 |
| OUT-01 | T5 |
| OUT-02 | T3, T5 |
| OUT-03 | T3, T4 |
| OUT-04 | T3, T5 |
| OUT-05 | T3, T5 |
| RUN-01, RUN-02 | T6 |
| CLI-01, CLI-02 | T7 |
| EXC-01..03 | T5 |
| REC-01, REC-05 | T4 |
| REC-02 | T3, T4 |
| REC-03 | T3, T7 |
| REC-04 | T7 |
| DOC-01, DOC-02 | T8 |
| TST-01 | T1, T2 |
| TST-02 | T4, T5 |
| TST-03 | T1 |

| CAP-07 | T9 |
| DOC-03 | T10 |
| EXC-04 | T11 |

31/31 mapped.
