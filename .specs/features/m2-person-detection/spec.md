# M2 — Person Detection & Models Pull Specification

**Brief**: `brief.md` (binding) · **Project**: FR-04, FR-10, NFR-01/03/06/07 · **Scope**: Large

## Problem Statement

`vlts run` shows frames but sees nobody: the analysis is `empty_analysis`. Every model-backed stage (person
now, face in M4, expression in M6) needs pretrained weights that are never committed (AD-002), so users
need one verified way to fetch them. M2 delivers that command (`vlts models pull`) first, because lane C
depends on it, and then the first real stage: a person detector on ONNX Runtime with CUDA, so boxes
appear on screen with a provisional ID until ByteTrack arrives in M3.

## Goals

- [ ] `vlts models pull` fetches every catalogued model over https, verifies SHA-256 and writes it atomically; `vlts models list` shows what is there.
- [ ] Every person in a webcam/video/image/screen frame gets a box and an ID label in the live window and the recording.
- [ ] Inference really runs on the RTX 4050 (CUDA EP active, not only "available"), with a CPU fallback.
- [ ] Detector latency at 720p, warm, measured and reported (median of ≥ 30 runs), inside the 33 ms frame budget.

## Out of Scope

| Feature | Reason |
| ------- | ------ |
| Stable track IDs across frames (ByteTrack) | M3 (FR-05). M2 numbers people per frame, provisionally. |
| Face detection/landmarks, expression | M4, M6. M4 only reuses `models pull` and the ORT session helper. |
| Detect-every-N, FP16, IO binding, TensorRT EP | R1 owns optimisation (AD-007); only if M2 is far over budget. |
| Download progress bar, resumable downloads, mirrors | Files are ≤ 100 MB; a failed pull is simply retried. |
| Choosing a detector size at the CLI | One catalogued detector (YOLOX-tiny); a second size is one `ModelAsset` later. |
| `rtmlib` as a dependency | Spike: own adapter needs less glue (see design). |
| Pose keypoints (RTMPose) | R3. |

---

## Assumptions & Open Questions

| Assumption / decision | Chosen default | Rationale | Confirmed? |
| --------------------- | -------------- | --------- | ---------- |
| Which detector weights | OpenMMLab `yolox_tiny_8xb8-300e_humanart` (person-only, Apache-2.0 model zoo), member `end2end.onnx` of the official `onnx_sdk` zip | The brief's OpenMMLab source; person-only head; 14 ms at 720p vs 31 ms for YOLOX-s (spike) | y (spike) |
| OpenMMLab ships only `.zip` archives | `ModelAsset` gains optional `archive_member`; `sha256` always pins the file Vultus stores (the extracted ONNX) | No mirror hosts the bare ONNX (spike); additive field, default `None`, M4 unaffected | proposed at checkpoint 1 |
| Default models directory | `models/` relative to the working directory; `--models-dir` or env `VLTS_MODELS_DIR` override it | Brief; same default `.gitignore` already covers | y |
| `vlts models pull` with no names | pulls every catalogued model | Brief: `pull [NAME…]` | y |
| One model fails during a multi-model pull | the others are still attempted; exit 1 at the end | A failed mirror should not block unrelated models | y |
| A present file with a wrong hash | `list` shows `corrupt`; `pull` replaces it | Same rule as M5 `fetch` | y |
| Missing detector model on `vlts run` | warning with the hint `run: vlts models pull person-yolox-tiny`, run continues without detection | "Detector on by default once models exist"; `vlts run` must still work with no models | y |
| Disabling detection | `--no-detect` flag | Brief leaves it to M2; also lets M1 behaviour be run unchanged | y |
| Score threshold | 0.5, constant in the adapter | Sane default for a person-only head; tunable later without a contract change | y |
| Provisional IDs | per frame, `1..n` left to right by box centre; documented as replaced by M3 | Brief; known break of the `Tracker` "never reused" clause, accepted until M3 | proposed at checkpoint 1 |
| Missing vs corrupt model when a stage opens it | `require_model` verifies the SHA-256: absent → `MissingModelError` (warn, skip the stage); other hash or unloadable ONNX → `CorruptModelError` (exit 1). Project-wide policy | Project master, 2026-12-05 (M4 follows it); hashing 20 MB once at start costs a few ms | y |
| CUDA unavailable | one warning naming the reason, inference on CPU | NFR-08 spirit: degrade, never crash | y |

**Open questions:** none — all resolved or logged above.

---

## User Stories

### P1: Pull and list pretrained models ⭐ MVP (first task — lane C depends on it)

**User Story**: As a user who cloned the repo, I want one command that downloads the pretrained models from
their official sources and proves they are the pinned files, so that every stage can run without weights in git.

**Acceptance Criteria**:

1. **MOD-01** WHEN `vlts models pull NAME` is run for a catalogued model that is not present THEN it SHALL download it over https, verify its SHA-256 and place it at `<models_dir>/<name>/<filename>`, printing `NAME: downloaded <path>`.
2. **MOD-02** WHEN the downloaded (or extracted) file's SHA-256 differs from the pinned one THEN nothing SHALL be left at the target or beside it (no temp file), the message SHALL name the model, the expected and the actual hash, and the exit code SHALL be 1.
3. **MOD-03** WHEN the target already exists with the pinned SHA-256 THEN no download SHALL happen and it SHALL print `NAME: present <path>`; WHEN it exists with another hash THEN it SHALL be downloaded again and replaced.
4. **MOD-04** WHEN the asset names an `archive_member` THEN the archive SHALL be downloaded to a temp file in the model's directory, only that member extracted, verified and renamed into place, and the archive deleted — on success and on failure.
5. **MOD-05** WHEN a name is not in the catalogue THEN the command SHALL exit 2 before any download, listing the known names; WHEN no name is given THEN every catalogued model SHALL be pulled.
6. **MOD-06** WHEN one model of several fails (network error, hash mismatch) THEN the others SHALL still be pulled and the exit code SHALL be 1 after all were attempted; a network error SHALL leave no partial file.
7. **MOD-07** WHEN `vlts models list` is run THEN one line per catalogued model SHALL show name, status `present | missing | corrupt`, licence and path, without network access.
8. **MOD-08** WHEN `--models-dir DIR` is given (or `VLTS_MODELS_DIR` is set) THEN `pull`, `list` and `run` SHALL use DIR instead of `models/`.
9. **MOD-09** WHEN an adapter needs a model that is not present THEN `require_model` SHALL raise `MissingModelError`; WHEN the file's SHA-256 is not the pinned one THEN it SHALL raise the distinct `CorruptModelError`; both messages SHALL end with `run: vlts models pull <name>`.
10. **MOD-10** WHEN a catalogue is built with two assets of the same name THEN construction SHALL fail (programming error, caught by tests).

**Independent Test**: `vlts models pull person-yolox-tiny` on a clean clone writes the ONNX, a second run prints `present`; tests do the same against a local opener with a synthetic zip.

---

### P1: Inference on the GPU with CPU fallback ⭐ MVP

**User Story**: As a user with an NVIDIA GPU, I want ONNX models to run on CUDA out of the box, and to be told
plainly when they run on the CPU instead.

**Acceptance Criteria**:

1. **GPU-01** WHEN `vultus` is installed without extras THEN `onnxruntime-gpu` (same version M5 pinned, ≥ 1.32) and the CUDA 13 / cuDNN 9 runtime wheels it needs SHALL be installed as runtime dependencies.
2. **GPU-02** WHEN a session is opened with the default providers THEN the CUDA DLLs SHALL be preloaded first and the session SHALL report `CUDAExecutionProvider` as active on a machine with a working NVIDIA driver (verified on the RTX 4050, heavy).
3. **GPU-03** WHEN CUDA cannot be used THEN the session SHALL run on `CPUExecutionProvider` and log exactly one warning per session saying inference runs on the CPU; ORT's own error spew SHALL not reach the terminal.
4. **GPU-04** WHEN `vlts doctor` runs THEN it SHALL show the installed ONNX Runtime version and providers, each catalogued model's status, and — when the person model is present — the providers a real session actually uses (e.g. `CUDAExecutionProvider`).

**Independent Test**: heavy test opens a session on the pulled model and asserts CUDA is active; fast test forces CPU and asserts the active list.

---

### P1: Detect people ⭐ MVP

**User Story**: As a user, I want every person in the frame boxed so that later stages know where people are.

**Acceptance Criteria**:

1. **DET-01** WHEN a frame of any size is given THEN the detector SHALL letterbox it to the model's square input (keep aspect ratio, scale `s = min(S/H, S/W)`, image top-left, pad value 114, BGR, no normalisation) and run the model once.
2. **DET-02** WHEN the model returns boxes in input space THEN each SHALL be mapped back to frame pixels (divide by `s`) and clipped to `[0, W] × [0, H]`; a box with nothing left after clipping SHALL be dropped.
3. **DET-03** WHEN a box's score is below the threshold (0.5) or its label is not person (0) THEN it SHALL be dropped; kept detections SHALL be returned sorted by score, highest first, scores in `[0, 1]`.
4. **DET-04** WHEN a frame contains no person (e.g. a synthetic uniform or golden frame) THEN `detect` SHALL return an empty sequence.
5. **DET-05** WHEN the detector processes consecutive frames of the same size THEN it SHALL reuse its letterbox and input buffers (no per-frame allocation of large buffers, NFR-03) and never mutate the frame's image (AD-012).
6. **DET-06** WHEN the model file is missing THEN construction SHALL raise `MissingModelError` (MOD-09); WHEN it is not a loadable ONNX or its input is not a static `1×3×S×S` THEN construction SHALL raise `CorruptModelError` naming the path and the pull hint.

**Independent Test**: fast — synthetic ONNX returning scripted boxes proves letterbox/rescale/clip/filter end-to-end;
heavy — real model returns no detection on golden frames, and boxes on a webcam person (manual).

---

### P1: People on screen in `vlts run` ⭐ MVP

**User Story**: As a user, I want `vlts run` to show a box and an ID for each person without extra flags.

**Acceptance Criteria**:

1. **TRK-01** WHEN the provisional tracker receives a frame's detections THEN it SHALL return one track per detection with IDs `1..n` assigned left to right by box centre x (ties by y), keeping each box and score.
2. **RUN-03** WHEN `vlts run` starts and the person model is present and `--no-detect` is not given THEN every frame SHALL be analysed as detect → track → `SceneAnalysis` with one `PersonObservation` per track (no face), so the window and the recording draw the boxes and `#id` labels.
3. **RUN-04** WHEN the person model is missing THEN `vlts run` SHALL print one warning ending with `run: vlts models pull person-yolox-tiny` and run without detection; WHEN `--no-detect` is given THEN no model SHALL be opened.
4. **RUN-05** WHEN the detector fails to load (corrupt model) THEN `vlts run` SHALL print the error with the pull hint and exit 1, closing everything it opened.

**Independent Test**: `vlts run --source video --path golden.mp4 --no-window --record out.avi` with a synthetic model re-pinned in place of the person asset draws the scripted box (`tests/test_cli_run_people.py`).

---

### P2: Performance measured

**User Story**: As the author, I want the detector's real cost on my GPU so R1 starts from numbers.

**Acceptance Criteria**:

1. **PERF-01** WHEN the heavy benchmark runs on the RTX 4050 THEN it SHALL report the median latency of `detect` on a 1280×720 frame over ≥ 30 warm runs (after ≥ 5 warm-up runs) and SHALL fail if the median exceeds 33 ms.

---

## Edge Cases

- WHEN the frame is smaller than the model input THEN it SHALL be upscaled (`s > 1`) like any other (DET-01).
- WHEN the frame is exactly `S × S` THEN `s = 1` and boxes are unchanged except for clipping.
- WHEN the model returns zero rows THEN `detect` returns `()`.
- WHEN the model returns a box with `x1 ≥ x2` or non-finite values THEN that row SHALL be dropped, never raise.
- WHEN the frame size changes mid-stream (e.g. screen resolution) THEN buffers are reallocated once and detection stays correct.
- WHEN the download is interrupted (Ctrl+C) THEN temp files SHALL be removed (`finally`), target untouched.
- WHEN a URL is not https (programming error in a catalogue) THEN `ModelAsset` already refuses it (M0 contract).
- WHEN `archive_member` is absolute, contains `..` or a backslash THEN `ModelAsset` SHALL refuse it.
- WHEN the archive does not contain the member THEN pull SHALL fail with a message naming the member, leaving nothing behind.

## Implicit-Requirement Dimensions

| Dimension | Resolution |
| --------- | ---------- |
| Input validation & bounds | `ModelAsset` (+ `archive_member`) validation; model input shape checked at load (DET-06); unknown names exit 2 (MOD-05) |
| Failure / partial-failure | atomic temp + rename, cleanup in `finally` (MOD-02, MOD-04, MOD-06) |
| Idempotency / retry | `pull` twice = no second download (MOD-03); a failed pull is simply re-run |
| Auth boundaries & rate limits | N/A because sources are public https files without auth |
| Concurrency / ordering | unique temp names per pull (two concurrent pulls cannot corrupt each other; last rename wins with an identical, verified file) |
| Data lifecycle / expiry | N/A because models are kept until the user deletes `models/`; no cache eviction |
| Observability | per-model result lines; one CPU-fallback warning (GPU-03); doctor lines (GPU-04); measured latency (PERF-01) |
| External-dependency failure | network errors → per-model failure, exit 1 (MOD-06); CUDA missing → CPU (GPU-03) |
| State-transition integrity | model status `missing → present`, `corrupt → present` only through a verified rename |

---

## Requirement Traceability

| Requirement ID | Story | Phase | Status |
| -------------- | ----- | ----- | ------ |
| MOD-01..10 | P1 models pull | Tasks T1–T2 | Implementing |
| GPU-01..04 | P1 GPU | Task T3 | Implementing |
| DET-01..06 | P1 detect | Tasks T4–T5 | Implementing |
| TRK-01, RUN-03..05 | P1 run | Tasks T4, T6–T7 | Implementing |
| PERF-01 | P2 perf | Task T5 (heavy) | Implementing (13.03 ms) |

**Coverage:** 25 total, 25 mapped to tasks, 0 unmapped.

## Success Criteria

- [ ] Clean clone: `uv sync` → `vlts models pull` → `vlts run --source webcam` shows boxes on people at ≥ 20 FPS.
- [ ] `vlts doctor` shows the session's active provider is CUDA on the RTX 4050.
- [ ] `uv run poe check` exits 0, coverage ≥ 87 %, heavy tests pass on the owner's machine.
