# M1 — Capture & Display Validation (final re-verification: fix iteration 3 + multi-monitor)

**Date**: 2026-12-05
**Spec**: `.specs/features/m1-capture/spec.md` (31 ACs + 7 edge cases; CAP-07, EXC-04 and DOC-03 were added after verification in `1378abf`; the negative-device edge case was amended in `0104c69`)
**Diff range**: `abd0f89..e77ebff` (HEAD `e77ebff8611cef556568bb020decc5583352f099`; 62 files, +3098/−60). The closure commit is `e77ebff` (tests only). T1–T8 are `b192e68..4efdc9d`, the docs sync is `900e00e`, fix iteration 1 is `2712ed6`, `2390d33`, `0104c69`, fix iteration 2 is `0499627`, fix iteration 3 is `93716af`, the multi-monitor amendment is `1378abf` (spec/tasks), `8ba6010` (T9), `5ed09db` (T10), `7ba4b97` (T11) and `1abcffc` (design sync).
**Verifier**: an independent sub-agent (author ≠ verifier), evidence-or-zero. The new ACs were checked against the spec text, not against the tasks or the commit messages.
**Verdict**: **PASS** (closure `e77ebff`). Both remaining gaps are closed: Q14 and Q09 are now killed, and 3 extra verifier mutants on the same call sites are killed too. All gates are green: check 0 (301 fast passed), coverage 99.47 %, heavy 39/39. **31/31 ACs PASS**, sensor **59/59 killed**. See "Closure (e77ebff)" under Iterations.

*Previous verdict (multi-monitor run at `1abcffc`):* **FAIL (narrow)**. Every gate is green. All three iteration-2 survivors (P01, P03, P06) are killed. The two hang-only detections (P04, P07) now fail cleanly through `pytest-timeout` (rc 1, 60 s). All 35 earlier mutants still die. Of 14 new mutants on the multi-monitor code, 2 survive. Both are call-site anchoring gaps; the source behaves correctly in each case:
- **Q14** (CAP-07): the window would open at the frame's full size instead of fitting it into 1280×720. No test shows the window a frame larger than 1280×720, so the `fit_within` call in `window.py:81` is not pinned. Only the pure function is pinned (`test_layout.py:35`, 3840×1080 → 1280×360).
- **Q09** (DOC-03): the probe could flag monitor 1 as primary instead of the monitor Windows flags. The heavy doctor test only counts `" primary"` (`test_cli_doctor.py:93`) and does not check which monitor carries it. On this machine the primary is monitor 2.

---

## Gate Check

| Gate | Command | Exit | Result |
| ---- | ------- | ---- | ------ |
| Quick / build | `uv run poe check` (format check → ruff → pyright strict → fast tests) | **0** | 135 files formatted, ruff "All checks passed!", pyright 0 errors / 0 warnings, **301 passed**, 38 deselected (heavy). The `timeout-2.4.0` plugin is active (`timeout: 60.0s`, method `thread`) |
| Coverage | `uv run poe coverage` | **0** | **99.47 %** (floor 87 %). Missed lines: `capture/adapters/opencv.py` 16-17 and `cli/doctor.py` 82-83 (the ONNX Runtime import path, unchanged) |
| Heavy | `uv run pytest -m heavy -W error::pytest.PytestUnhandledThreadExceptionWarning` (real webcam + both monitors) | **0** | **38 passed, 0 failed** in 21 s |

- Test count: 339 = 301 fast + 38 heavy (iteration 2: 328 = 296 + 32).
  - +5 fast: `test_monitors.py` × 2, and `test_the_screen_source_gets_the_monitor_asked_for_or_none_for_the_primary` × 3.
  - +6 heavy: `test_without_a_monitor_number_the_screen_source_captures_the_primary_monitor`, `test_multi_monitor.py` × 4 (monitors 1 and 2, drags 1→2 and 2→1) and `test_closing_the_window_ends_an_image_hold`.
- No test was deleted. `RecordingWindow` moved from `tests/test_cli_run.py` to `tests/fakes.py:135-156`, as AGENTS.md asks, and gained a `holds` counter.
- One assertion became stronger: `test_window.py:50` now compares the affinity with the spec literals `0x11` / `0x00`, not with the code's constants.
- No skips.

## Task Completion

| Task | Status | Notes |
| ---- | ------ | ----- |
| T1 file sources + contract | Done | — |
| T2 webcam / screen | Done | The unplugged-camera path and the MSMF backend are review-only (by design) |
| T3 output domain | Done | — |
| T4 annotator + recorder | Done | — |
| T5 live window + exclusion | Done | The iteration-2 residuals are closed: the 0x11 literal is pinned (P06 killed) and closing the window ends the hold (P03 killed) |
| T6 runner | Done | — |
| T7 `vlts run` | Done | Video no longer holds (P01 killed by `holds` count) |
| T8 `vlts doctor` | Done | — |
| T9 default to the primary monitor | Done | Domain, adapter and CLI pass-through are pinned (Q01–Q07 killed). Residual: CAP-07's "window fits the wide frame into 1280×720" has no call-site test (Q14). **Closed in `e77ebff`** (Q14 killed) |
| T10 doctor flags the primary | Done | The format is pinned (Q10, Q11 killed). Residual: the heavy test does not check *which* monitor is flagged (Q09). **Closed in `e77ebff`** (Q09 killed) |
| T11 exclusion on every monitor | Done | Both monitors, placed and dragged, with a non-excluded control (Q12 killed) |

---

## Spec-Anchored Acceptance Criteria

| AC | Spec-defined outcome | `file:line` + assertion | Result |
| -- | -------------------- | ----------------------- | ------ |
| CAP-01 | BGR uint8 H×W×3; indices 0,1,2…; timestamps non-decreasing | `tests/capture/test_frame_source_contract.py:37` `[frame.index …] == list(range(len(frames)))`; `:39` `timestamps == sorted(timestamps)`; `:40-41` uint8 / 3 dims / 3 channels. Runs on List, Video, Image and, in heavy, Webcam and Screen (M08 killed). | PASS |
| CAP-02 | Second `close()` is a no-op; `read()` → `None` | `test_frame_source_contract.py:46-49` `close(); close(); read() is None` | PASS |
| CAP-03 | Every frame in order; `t = index/fps` (30 fallback); then `None` forever | `tests/capture/test_video_source.py:18,20,28`; `tests/capture/test_timing.py:15,20-21`; `test_frame_source_contract.py:61` `[None, None, None]` (M06, M07 killed) | PASS |
| CAP-04 | Frame 0 at 0.0, then `None`; gray/alpha → BGR | `tests/capture/test_image_source.py:20-22,31-34,44` | PASS |
| CAP-05 | MSMF, request 1280×720, latest frame, t = s since open | heavy `tests/capture/test_live_sources.py:48` `{(w,h)} == {(1280, 720)}`; `:80-87` injected clock `[0.5, 1.25]`. **Review-only, by design:** `webcam.py:27` `cv2.CAP_MSMF`; default `time.monotonic`; one `read()` per call (latest-frame behaviour is MSMF's, per the spike) | PASS (review items) |
| CAP-06 | BGR grab of whole monitor N; t since open | heavy `test_live_sources.py:60` size `== monitors[1]`; `:90-97` `[0.25, 1.0]` | PASS |
| **CAP-07** | No `--monitor` → the monitor flagged primary (else 1); `--monitor 0` = all monitors; the window's first size fits that wide frame into 1280×720 (3840×1080 → 1280×360) | **Domain:** `tests/capture/test_monitors.py:13` Hypothesis `default_monitor(flags) == flags.index(True) + 1 if True in flags else 1`; `:17` `default_monitor([False, True]) == 2` (Q01, Q02, Q03 killed). **Adapter, heavy:** `test_live_sources.py:113` `ScreenSource().monitor == primary`, where `primary` is the monitor mss flags (monitor 2 here); `:115` frame size `==` that monitor's (Q04, Q05 killed). **CLI:** `tests/test_cli_run.py:327` `(code, asked) == (0, [monitor])` for no flag → `None`, `--monitor 2` → `2` and `--monitor 0` → `0` (Q06, Q07 killed). **Window fit:** pure `tests/output/test_layout.py:35` `fit_within(3840, 1080, 1280, 720) == (1280, 360)`. **Call site, new in `e77ebff`:** heavy `tests/output/test_window.py:249-262` shows a 3840×1080 frame to a real `LiveWindow` and reads `cv2.getWindowImageRect(title)`; `:261` `abs(width - 1280) <= 2`, `:262` `abs(height - 360) <= 2`. These are the spec's own numbers. Q14 is killed (`2560 <= 2`), as are V1 and V3. | **PASS** (was PARTIAL) |
| OUT-01 | Frame + every annotation + FPS overlay | heavy `tests/output/test_window.py:202` shape `(300, 400)`; `:204` >20 white px in the overlay region; `:206` person-box edge `== track_colour(1)` on >90 % (M22, N07 killed) | PASS |
| OUT-02 | q/Q/Esc or close → STOP, else CONTINUE | `tests/output/test_keys.py:10,15` (M03 killed); heavy `test_window.py:128,130` (q, Q, Esc), `:144` (close) | PASS |
| OUT-03 | Person box, `#<id>`, face box, `<expr> <round(c×100)>%`, stable colour | `tests/output/test_annotation.py:13,17-20,30-32`; `tests/output/test_annotate.py:57-59,68,78-79` (M11, M12 killed) | PASS |
| OUT-04 | Paced window never runs ahead of `t − t₀`; live never waits | Adapter: heavy `test_window.py:106` `waited >= 0.18`, `:119` `waited < 1.0`. Decision: `tests/test_cli_run.py:154` `window_options(...) == WindowOptions(...)` × 4 (M16, N03 killed). Call site: `test_cli_run.py:281` `RecordingWindow.built == [expected]` (N01, N02, P02 killed) | PASS |
| OUT-05 | EMA α = 0.1 of the instantaneous rate between `show()` calls; `FPS --` before the 2nd | Domain: `tests/output/test_fps.py:16,24,38-40` (M04 killed); `test_annotation.py:40`. Window: heavy `test_window.py:246`, where the overlay after the 2nd `show()` differs from `FPS --` (N06, P05 killed) | PASS |
| RUN-01 | read → analyse → emit → show, then next read | `tests/runtime/test_sequential_runner.py:70-82` exact journal | PASS |
| RUN-02 | End after `None`/STOP; `RunStats`; last frame delivered; nothing closed | `test_sequential_runner.py:112-116,124,135,143` (M13, M14 killed) | PASS |
| CLI-01 | Open/run/close, empty analysis, `frames: <n>  fps: <x.x>`, exit 0 | `tests/test_cli_run.py:49-52` `code == 0`, `SUMMARY.fullmatch`, `== GOLDEN_FRAMES`; `test_sequential_runner.py:152` empty analysis; `test_cli_run.py:188-190,208-210` closed; `:280` window path exits 0 | PASS |
| CLI-02 | Image + window: last frame held **until the user quits (q/Esc/close)**; video does not hold (Assumption) | q: heavy `test_cli_run.py:237-238` `0 <= returned_at - pressed_at[0] < 0.5` (M21, N10, N11 killed). **Close, new:** heavy `:309-310` WM_CLOSE posted at 0.6 s, `0 <= returned_at - closed_at[0] < 0.5`. P03 (drop `self._visible()`) now fails this test via the 60 s pytest-timeout (rc 1). **No hold for other sources, new:** `:282` `RecordingWindow.holds == (1 if source == "image" else 0)`. P01 (`source in FILE_SOURCES`) fails at `[video]`. Esc goes through `signal_for_key` (`test_keys.py`). | **PASS** (was PARTIAL) |
| EXC-01 | `--source screen` → affinity **`WDA_EXCLUDEFROMCAPTURE` (0x11)** by unique title | Call site: `test_cli_run.py:281` screen → `exclude_from_capture=True` (N01, N02 killed). Decision: `:154` (M15 killed). **Adapter, new:** heavy `test_window.py:50,57` `display_affinity(title) == 0x11`, the spec literal. P06 (`0x11 → 0x01`) fails with `assert 1 == 17`. Q13 (call-site argument `0x01`) fails the same way. | **PASS** (was PARTIAL) |
| EXC-02 | Exclusion fails → one warning naming the reason, keep running | heavy `test_window.py:226-228` `len(warnings) == 1`, `"not Windows" in message`, `signals == [CONTINUE, CONTINUE]` (M23 killed); `:90` missing HWND reason returned, not raised | PASS |
| EXC-03 | Non-screen → no affinity | Adapter: heavy `test_window.py:57` `[False-0]` `== 0x00` (N08 killed). Decision: `test_cli_run.py:154`. Call site: `:281` webcam/video/image → `False` | PASS |
| **EXC-04** | On every physical monitor, the excluded window, placed or dragged there, is not in that monitor's screen frames; a non-excluded window at the same place shows (control) | heavy `tests/output/test_multi_monitor.py:84-85`, parametrised over monitors `[1]`, `[2]`: control `share_seen(captured, exclude=False) > 0.9`, excluded `< 0.1`. `:90-91` over the pairs `[1-2]`, `[2-1]`: the window opens on one monitor, is moved onto the captured one, and gives the same two assertions. The frames come from the real `ScreenSource(captured)`, created before the window as in `vlts run`. `:63` `middle.size > 0` proves the window is on the captured monitor. Q12 (exclusion never applied) fails `[1]`. **Note:** this test alone cannot tell `WDA_EXCLUDEFROMCAPTURE` from `WDA_MONITOR`, because a black box also has < 10 % magenta (Q13 passes it). The literal 0x11 is pinned by EXC-01's test. | **PASS** |
| REC-01 | Annotated, no FPS overlay, 30 FPS, size = first frame | `tests/output/test_video_sink.py:46-48` (M09, M10 killed); `:73` annotations (N09 killed); `:117-126` no overlay (M24 killed) | PASS |
| REC-02 | `floor((t−t₀)·30)+1` frames | `tests/output/test_recording.py:30,41,45,59` (Hypothesis; M01, M02 killed); `test_video_sink.py:58` `== 4` | PASS |
| REC-03 | Bad suffix / missing parent → exit 2 before any source opens | `test_recording.py:75`; `test_cli_run.py` usage-error parametrisation: `code == 2`, complaint, `out == ""`, `opened == []`, no file (M17, M18 killed); `OUT.AVI` accepted | PASS |
| REC-04 | No `--record` → no file | `test_cli_run.py:53`; `test_video_sink.py:91` | PASS |
| REC-05 | Size change → `RecordingError`; CLI exit 1 | `test_video_sink.py:82`; `test_cli_run.py:208-210` | PASS |
| DOC-01 | One line per item; cameras / monitors `none`; exclusion; ONNX; exit 0 | `tests/test_cli_doctor.py:45` labels; `:31` aligned; `:60` `not installed`; `:74` version + providers; `:80` exclusion; `:99,107-116` cameras/monitors `none` and formatted (M19, N04, N05 killed); heavy `:87-95` exit 0 on this machine | PASS |
| DOC-02 | A raising probe → `error: <message>`; the others still print | `test_cli_doctor.py:37-41` (M20 killed) | PASS |
| **DOC-03** | `<n>: <W>x<H> at (<left>, <top>)`, ` primary` appended to the primary one | **Format:** `test_cli_doctor.py:108-116` exact line `"1: 1920x1080 at (-1920, 0), 2: 1920x1080 at (0, 0) primary"` from `MonitorInfo(..., primary=...)` (Q10, Q11 killed). **Probe, heavy:** `:93` `lines["monitors"].count(" primary") == 1` (Q08 `primary=False` killed). **Which monitor, new in `e77ebff`:** `:94-96` `" at (0, 0) primary" in lines["monitors"]`, so the flag sits on the monitor at the origin, which Windows defines as the primary (monitor 2 here). Q09 (`primary=number == 1`) is killed with `' at (0, 0) primary' in '1: 1920x1080 at (-1920, 0) primary, 2: 1920x1080 at (0, 0)'`, and so is V2. | **PASS** (was PARTIAL) |
| TST-01 | One `FrameSourceContract` over List, video, image, (heavy) webcam, screen | `test_frame_source_contract.py:25,64,72,80`; heavy `test_live_sources.py:25,33` | PASS |
| TST-02 | One `FrameSinkContract` over the fake, the recorder, (heavy) the window | `tests/output/test_frame_sink_contract.py:39,60,68`; heavy `test_window.py` `TestLiveWindowContract` | PASS |
| TST-03 | Golden video from a helper; deterministic; no binary committed | `tests/golden.py:17-32`; `tests/conftest.py:9-16`; `git ls-files` shows no media or weights | PASS |

**Status**: **31 PASS · 0 PARTIAL · 0 missing** of 31 (closure `e77ebff`; the `1abcffc` run had 29 / 2 / 0, with CAP-07 window fit and DOC-03 which-monitor partial). Of the 28 original ACs, 28 pass; iteration 2 had 26 / 2 / 0.

---

## Edge Cases

- [x] Missing `--path` → exit 2 (`"is not a file"`). Undecodable → exit 1 naming the path.
- [x] Camera index cannot be opened → exit 1 `camera N …`: heavy `test_cli_run.py` `test_an_unknown_device_exits_1_naming_it`; message built at `webcam.py:30`.
- [x] `--monitor N > n` → exit 1 naming the monitors: same heavy test; `test_live_sources.py:71`. Negative `--camera`/`--monitor` → exit 2 before any device opens (matches the amended spec).
- [x] Camera unplugged mid-run → warning + `None`. **Review-only, by design:** `webcam.py:43-46`.
- [x] Zero decodable frames → `frames: 0  fps: 0.0`, exit 0.
- [x] Exception escaping the run → everything closed: `test_cli_run.py:188-190` (Ctrl+C → 130), `:208-210` (RecordingError → 1).
- [x] `--no-window` + image → 1 frame, no wait: `test_cli_run.py:69`. P07 (window even with `--no-window`) now **fails** this test through pytest-timeout (rc 1) instead of hanging the gate.

---

## Multi-monitor

This machine has 2 physical monitors at 100 % scaling. mss monitor 1 is at (-1920, 0) and is not primary. Monitor 2 is at (0, 0) and is primary.

| What | Monitor 1 (left, secondary) | Monitor 2 (primary) | Evidence |
| ---- | --------------------------- | ------------------- | -------- |
| Default screen source | — | `ScreenSource()` picks monitor 2, and the frame size equals monitor 2's | heavy `test_live_sources.py:113,115`; Q04 (`monitor = 1`) is killed **because** the primary is not monitor 1 here |
| Excluded window placed on it | absent (< 10 % magenta), control present (> 90 %) | same | heavy `test_multi_monitor.py:84-85` `[1]`, `[2]` |
| Excluded window dragged onto it | from monitor 2: absent; control present | from monitor 1: absent; control present | heavy `test_multi_monitor.py:90-91` `[1-2]`, `[2-1]` |
| Doctor | listed as `1: … at (-1920, 0)` | listed, exactly one ` primary` on the line | heavy `test_cli_doctor.py:91-93`. *Which* monitor carries it is not asserted (Q09) |
| `--monitor 0` (all) | — | — | CLI passes `0` (`test_cli_run.py:327`). The pure fit to 1280×360 is pinned. The window's use of it is not (Q14) |

- **DPI scaling is documented, not tested**: spec Assumptions (`spec.md:56`) and design (`design.md:123,259,285`). Both screens run at 100 %. By design, `ScreenSource` creates `mss` (which makes the process DPI-aware) before any window (`screen.py:20`), and exclusion is per HWND. A mixed-DPI setup has never been exercised.
- The drag is emulated with `cv2.moveWindow` plus a pump of `waitKey`. It is not a real mouse drag, but the affinity is per window, so the path that matters (the window changing monitor after `SetWindowDisplayAffinity`) is covered.

---

## Discrimination Sensor

Each mutant is a string replacement in the working file. The file is copied to the scratch dir first and restored from that copy afterwards. The drivers are `mutate4.py` (P + Q), `mutate4b.py` (full-output follow-ups) and `mutate4c.py` (M/N regression), all reusing `mutate2.run`. Every pytest run has a **300 s outer timeout** that kills only the child process tree. Inside it, `pytest-timeout` (60 s) applies. `git stash` was never used. Every pattern matched HEAD exactly once. After all runs, `git status --porcelain` shows only `?? .specs/features/m1-capture/validation.md`. "Tests" lists the subset run: `fast` means `-m "not heavy"`; otherwise heavy tests run too.

### Regression: M01–M24, N01–N11 (35 mutants, re-run against `1abcffc`)

All **35 killed**, each by an assertion failure. None timed out. The mutants and their tests are unchanged from iteration 2 (see that report's rows). N01 and N02 are now killed by `test_cli_run.py:281` through `tests/fakes.RecordingWindow`. N08 is killed by `test_window.py:57` (`17 == 0`). N10 and N11 are killed by the q-hold test (`:237-238`).

### Iteration-2 mutants, re-run

| # | File | Change | Tests | Result |
| - | ---- | ------ | ----- | ------ |
| P01 | `cli/run.py:81` | `source is SourceKind.IMAGE` → `source in FILE_SOURCES` | all tests | **Killed** (survived before) by `test_cli_run.py:282` `[video]` (`holds == 0`) |
| P02 | `cli/run.py:76` | `paced=True` for every source | test_cli_run (fast) | Killed (`:281`) |
| P03 | `window.py:57` | hold loop without `self._visible()` | test_window + test_cli_run (heavy) | **Killed** (survived before) by pytest-timeout in `test_closing_the_window_ends_an_image_hold` (stuck at `:304`), rc 1 |
| P04 | `window.py:55` | hold ignores an earlier STOP | test_window + test_cli_run (heavy) | **Killed** by pytest-timeout in `test_hold_returns_at_once_when_the_user_already_quit` (`test_window.py:170`), rc 1. It hung before |
| P05 | `window.py:74` | FPS ticks on `frame.timestamp` | tests/output (heavy) | Killed (`test_window.py:246`) |
| P06 | `capture_exclusion.py:13` | `WDA_EXCLUDEFROMCAPTURE = 0x01` | tests/output + test_cli_doctor (heavy) | **Killed** (survived before) by `test_window.py:57` `assert 1 == 17` |
| P07 | `cli/run.py:74` | `if not no_window:` → `if True:` | test_cli_run (fast) | **Killed** by pytest-timeout in `test_an_image_is_one_frame` (`:67`), rc 1. It hung before |

### New mutants on the multi-monitor code

| # | File | Change | Tests | Result |
| - | ---- | ------ | ----- | ------ |
| Q01 | `capture/domain/monitors.py:9` | `enumerate(..., start=1)` → `start=0` | test_monitors | Killed (Hypothesis) |
| Q02 | `monitors.py:9` | fallback `1` → `0` (all monitors) | test_monitors | Killed |
| Q03 | `monitors.py:9` | first primary → last primary (`max(..., default=1)`) | test_monitors | Killed (Hypothesis) |
| Q04 | `capture/adapters/hardware/screen.py:23` | ignore the flags: `monitor = 1` | tests/capture (heavy) | Killed (`test_live_sources.py:113`) |
| Q05 | `screen.py:23` | flags read from `monitors` instead of `monitors[1:]` (off by one) | tests/capture (heavy) | Killed (`monitor 3 does not exist`) |
| Q06 | `cli/run.py:128` | `ScreenSource(monitor)` → `ScreenSource()` | test_cli_run (fast) | Killed (`:327`) |
| Q07 | `cli/run.py:128` | CLI resolves the default itself: `ScreenSource(1 if monitor is None else monitor)` | test_cli_run (fast) | Killed (`:327` `[args0-None]`) |
| Q08 | `capture/adapters/hardware/probe.py:60` | `primary=False` | test_cli_doctor (heavy) | Killed (`:93` `0 == 1`) |
| Q09 | `probe.py:60` | `primary=number == 1` (wrong monitor flagged) | test_cli_doctor (heavy) | Survived at `1abcffc`; **Killed** at `e77ebff` (`test_cli_doctor.py:94-96`) |
| Q10 | `cli/doctor.py:45` | suffix dropped (`""`) | test_cli_doctor (fast) | Killed (`:108`) |
| Q11 | `doctor.py:45` | suffix on the non-primary monitors | test_cli_doctor (fast) | Killed (`:108`) |
| Q12 | `window.py:82` | exclusion never applied (`if False and ...`) | test_multi_monitor (heavy) | Killed (`[1]`) |
| Q13 | `capture_exclusion.py:58` | `SetWindowDisplayAffinity(hwnd, 0x01)` (WDA_MONITOR) | test_multi_monitor → **survives**; tests/output → killed | Killed by `test_window.py:57` (`1 == 17`). `test_multi_monitor.py` alone does not discriminate it (see EXC-04) |
| Q14 | `window.py:81` | `resizeWindow(frame.width, frame.height)` (no fit into 1280×720) | tests/output + test_cli_run (heavy) | Survived at `1abcffc`; **Killed** at `e77ebff` (`test_window.py:261`, `2560 <= 2`) |

### Closure mutants (verifier's own, against `e77ebff`)

| # | File | Change | Tests | Result |
| - | ---- | ------ | ----- | ------ |
| V1 | `window.py:81` | `fit_within(frame.width, frame.height, …)` → `fit_within(frame.height, frame.width, …)` (axes swapped) | tests/output/test_window.py (heavy) | Killed by `:261` (`abs(202 - 1280)`) and the overlay test (`(400, 300) == (300, 400)`) |
| V2 | `probe.py:60` | `primary=bool(monitor.get("is_primary", False))` → `primary=not monitor.get("is_primary", False)` | test_cli_doctor (heavy) | Killed by `:94-96` (the flag lands on `(-1920, 0)`) |
| V3 | `window.py:14` | `_MAX_INITIAL_SIZE = (1280, 720)` → `(1920, 1080)` | tests/output/test_window.py (heavy) | Killed **only** by the new test, `:261` (`abs(1920 - 1280)`) |

**Sensor depth**: 59 mutants: the 35 regression mutants, the 7 from iteration 2, 14 on T9–T11 (domain rule, adapter default, CLI pass-through, probe flag, doctor suffix, window exclusion and window fit) and 3 closure mutants (V1–V3).
**Result**: **59/59 killed**, 0 survived. At `1abcffc` it was 54/56, with Q09 and Q14 surviving. At `e77ebff`, Q09, Q14 and V1–V3 were run one at a time. Each file was copied to the scratchpad first and copied back afterwards, under `timeout 300`, without `git stash`, and `git status --porcelain` was clean after each run. The other 54 mutants were not re-run. `e77ebff` only adds assertions to tests and changes no source file, so their earlier kills still stand.

---

## Code Quality / Rules

| Check | Status |
| ----- | ------ |
| Architecture AD-003 (`tests/test_architecture.py` in the gate) | PASS. `default_monitor` is pure in `capture/domain` (stdlib only); `mss` stays in `capture/adapters/hardware` |
| No `Any` added in `src/` or `tests/` within `0499627..HEAD` (grep of the added lines) | PASS |
| Vocabulary: no `emotion`/`feeling`/`sentiment` added in `abd0f89..HEAD` | PASS |
| No media or weights tracked (`git ls-files`) | PASS |
| Tests: Hypothesis first for the new domain rule (`test_monitors.py:10`); fakes in `tests/fakes.py` (`RecordingWindow` moved there); no mocks (`monkeypatch` swaps constructors only); heavy marker on all hardware tests | PASS |
| `pytest-timeout` added as a dev dependency with `timeout = "60"` (`pytest.toml:6`); hung tests now fail | PASS |
| Spec-anchored outcome check | PASS at `e77ebff` (31/31); it was PARTIAL at `1abcffc`: CAP-07 (window fit), DOC-03 (which monitor) |
| Guidelines: `AGENTS.md`, `.specs/STATE.md`, `poe_tasks.toml`, `.coveragerc` | PASS |

---

## Iterations

| Round | Range / HEAD | Verdict | ACs (PASS/PARTIAL/missing) | Sensor | What it closed |
| ----- | ------------ | ------- | -------------------------- | ------ | -------------- |
| Initial | `abd0f89..4efdc9d` | FAIL | 20 / 6 / 2 of 28 | 16/24 (8 survived; M17 hung) | — |
| Iteration 1 | `..0104c69` | FAIL | 23 / 5 / 0 of 28 | 31/35 (N01, N02, N06, N11 survived) | All 8 initial survivors and the M17 hang; `window_options`, injectable probes, overlay/warning/30 FPS/clock pins; negative-device edge case amended |
| Iteration 2 | `..0499627` | FAIL (narrow) | 26 / 2 / 0 of 28 | 39/42 (P01, P03, P06 survived; P04, P07 only by hang) | N01, N02, N06, N11; window call site per source; `pressed_at` race |
| Iteration 3 | `..93716af` | (folded into this run) | 28 / 0 / 0 of 28 | P01–P07 all killed | P01 (`holds` counter, fake moved to `tests/fakes.py`), P03 (WM_CLOSE hold test), P06 (literal 0x11), P04/P07 now fail through `pytest-timeout` |
| Multi-monitor | `1378abf..1abcffc` (T9–T11) | FAIL (narrow) | 29 / 2 / 0 of 31 | 54/56 (Q09, Q14 survived) | CAP-07 default monitor (domain, adapter, CLI), DOC-03 format and count, EXC-04 on both monitors, placed and dragged, with a control |
| Closure | `..e77ebff` | **PASS** | **31 / 0 / 0 of 31** | **59/59** | Q14 (window fit call site) and Q09 (which monitor is primary) |

### Closure (e77ebff)

- **Change**: tests only. `tests/output/test_window.py:249-262` adds a heavy test: a 3840×1080 frame opens a window of 1280×360 ± 2 (CAP-07). `tests/test_cli_doctor.py:94-96` asserts `" at (0, 0) primary"` (DOC-03). Both assertions use the numbers and wording of the spec.
- **Gates**: `uv run poe check` exit **0** (format, ruff, pyright strict, **301 passed**, 39 deselected). `uv run poe coverage` exit **0**, **99.47 %** (floor 87 %; the same 4 missed lines). `uv run pytest -m heavy` exit **0**, **39 passed** (38 + the new window test).
- **Mutants**: Q14 is killed (`test_window.py:261`, `2560 <= 2`). Q09 is killed (`test_cli_doctor.py:94-96`). Verifier mutants V1 (axes swapped), V2 (`is_primary` negated) and V3 (size cap 1920×1080) are killed. V3 is killed only by the new test. Total **59/59**.
- **Hygiene**: no `git stash`. Each file was copied to the scratchpad and back. At the end `git status --porcelain` shows only `?? .specs/features/m1-capture/validation.md`.

---

## Review-Only Items (untestable by design, code matches spec)

- CAP-05 MSMF backend: `webcam.py:27` `cv2.CAP_MSMF`. Latest-frame behaviour comes from the backend (spike).
- Unplugged camera mid-run: `webcam.py:43-46` warning, then `close()`, then `None`.
- EXC-02 `SetWindowDisplayAffinity` failure string: `capture_exclusion.py:59` goes through the same warning line as the tested "not Windows" reason.
- CAP-07 "no monitor flagged → monitor 1": pinned in the domain (`test_monitors.py:13`). Hardware where mss flags nothing cannot be produced here; the adapter just passes the flags through (`screen.py:23`).
- DPI scaling (mixed or non-100 %): documented in spec Assumptions and design; `mss.MSS()` is created before the window (`screen.py:20`). Not tested.

## Remaining Ranked Gaps → Fix Tasks

1. **[Done in `e77ebff`]** **The window-fit call site is not pinned** (CAP-07 "the window's first size fits that wide frame into 1280×720"; `src/vultus/output/adapters/hardware/window.py:81`; Q14 survives). Add a heavy test in `tests/output/test_window.py`. Show one 3840×1080 frame and assert that `cv2.getWindowImageRect(title)[2:]` equals `(1280, 360)`, with ±2 px tolerance for borders. *Done when:* Q14 is killed. **Minor**
2. **[Done in `e77ebff`]** **Doctor's primary flag is not tied to the real primary monitor** (DOC-03 "` primary` appended to the primary one"; `src/vultus/capture/adapters/hardware/probe.py:60`; Q09 survives). In the heavy doctor test, assert that the `primary` monitor is the one at `(0, 0)`, since Windows always places the primary there: e.g. `"at (0, 0) primary" in lines["monitors"]`. Alternatively, compare with the mss `is_primary` entry, as `test_live_sources.py:100-113` does. *Done when:* Q09 is killed. **Minor**
3. *(Optional, cosmetic)* `test_multi_monitor.py` checks "no magenta" and so accepts the WDA_MONITOR black box (Q13). EXC-01's literal test covers this. Comparing the grabbed region with a grab taken before the window opened would make EXC-04 self-sufficient.

## Proposed Lessons (not recorded; the Verifier changes only this file)

Rows 1–9 from the earlier reports and the four iteration-2 rows still apply; their mutants are now killed. New rows:

| Signal | Source | Lesson text |
| ------ | ------ | ----------- |
| `surviving_mutant` | Q14 `window.py:81` | When a spec gives a worked example for an adapter (a size, a limit), drive the adapter with an input that triggers it. Testing only the pure helper leaves the call site free. |
| `surviving_mutant` | Q09 `probe.py:60` | On real hardware, assert *which* item carries a flag, not only how many do. A count lets the flag land on the wrong item. |
| `spec_precision_gap` | Q13 `test_multi_monitor.py:85` | "Not captured" checked as "target colour absent" also accepts a blackout. To prove the content is gone, compare with what was behind it. |

## Requirement Traceability Update

| Requirement | New status |
| ----------- | ---------- |
| CAP-01..06, OUT-01..05, RUN-01..02, CLI-01..02, EXC-01..04, REC-01..05, DOC-01..02, TST-01..03 | Verified |
| CAP-07 | Verified (window fit closed in `e77ebff`) |
| DOC-03 | Verified (which monitor is flagged closed in `e77ebff`) |

## Summary

**Overall**: **FAIL (narrow)**. All 28 original ACs now pass. Iteration 3 closed P01, P03 and P06, and hung tests now fail instead of blocking the gate. The multi-monitor addition is mostly well anchored: EXC-04 is proven on both monitors, placed and dragged, with a control. Two small test additions remain (fixes 1–2, both Minor). The source needs no change.
**Spec-anchored check**: 29/31 PASS · 2 PARTIAL (CAP-07, DOC-03) · 0 missing
**Sensor**: 54/56 killed (51 by assertion + 3 by pytest-timeout); survivors Q09, Q14
**Gate**: check 0 (301 passed) · coverage 0 (99.47 %) · heavy 0 (38/38)

**After closure (`e77ebff`)**: **PASS**. Fixes 1 and 2 are done. Spec-anchored check 31/31 PASS. Sensor 59/59 killed. Gate: check 0 (301 passed) · coverage 0 (99.47 %) · heavy 0 (39/39).
