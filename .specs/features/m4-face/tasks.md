# M4 — Face & Landmarks Tasks

## Execution Protocol (MANDATORY -- do not skip)

Implement these tasks with the `tlc-spec-driven` skill: **activate it by name and follow its Execute flow and
Critical Rules.** Do not search for skill files by filesystem path. The skill is the source of truth for the full
flow (per-task cycle, sub-agent delegation, adequacy review, Verifier, discrimination sensor).

**If the skill cannot be activated, STOP and tell the user — do not proceed without it.**

---

**Design**: `.specs/features/m4-face/design.md`
**Status**: T1–T8 committed (9902024, 6d54dc2, cba04b7, 71e0ef8, 41d4a1c, a5db365, bbea6af; plus cf510a5
catalogue entries pulled forward from T8 at the project master's request; Verifier fixes 45d59b0, cb985e0; T8 after
merging M2 at b729e27). The webcam check needs a human. Originally: 8 tasks, one batch → executed inline by the milestone master; T8 waits for M2 on
`main`; Verifier = fresh sub-agent.

---

## Test Coverage Matrix

> Guidelines found: `AGENTS.md` (Hypothesis first, fakes in `tests/fakes.py`, no mocks, `heavy` marker),
> `.specs/STATE.md` AD-010, `pytest.toml`, `poe_tasks.toml`, `.coveragerc` (floor 87 %), brief (contract suites for
> both ports, no images of real people), `.specs/LESSONS.md` candidates L-001..L-005 applied as guidance.

| Code Layer | Required Test Type | Coverage Expectation | Location Pattern | Run Command |
| ---------- | ------------------ | -------------------- | ---------------- | ----------- |
| `shared.domain` (`checks`, `scene`) | unit, Hypothesis | SCN-01 accept/reject, equality excludes landmarks; moved helpers keep `Face`/`FaceLandmarks` tests green | `tests/shared/test_*.py`, `tests/face/test_domain.py` | `uv run poe test` |
| `face.domain` (`association`, `geometry`) | unit, Hypothesis properties + worked examples | ASC-01..05, FDT-02, LMK-01/02/04/05 1:1, every listed edge case | `tests/face/test_association.py`, `tests/face/test_geometry.py` | `uv run poe test` |
| `face.adapters` (yunet, landmarks) through seams | unit with hand-written fakes + contract suites | FDT-01..06, LMK-01..06, MDL-01/02/04 (subprocess `sys.modules`), TST-01/02 fast subjects | `tests/face/test_yunet.py`, `tests/face/test_landmarks.py`, `tests/face/test_*_contract.py` | `uv run poe test` |
| real YuNet / MediaPipe | `@pytest.mark.heavy` | contract suites on real models; `VULTUS_FACE_IMAGE` positive check; skip hints (TST-03) | `tests/face/test_real_models.py`, `*_contract.py` heavy subclasses | `uv run poe heavy` |
| `runtime.application.faces` | unit with fakes | SCN-02 every branch (no people, no faces, landmarker `None`, fit `None`, drop totals) | `tests/runtime/test_face_stage.py` | `uv run poe test` |
| `output.adapters.annotate` | unit on synthetic canvases | SCN-03/04 incl. out-of-canvas points, frame untouched (L-004: compare with expected background) | `tests/output/test_annotate.py` | `uv run poe test` |
| `cli/run.py` | integration via `CliRunner` + pure decision functions (L-002) | RUN-01..05 happy + missing (warn, skip) + corrupt (exit 1) + flags | `tests/test_cli_run.py` | `uv run poe test` |
| build config, `typings/` stubs | none | build gate (pyright strict over the adapter that uses them) | — | `uv run poe check` |

## Gate Check Commands

| Gate Level | When to Use | Command |
| ---------- | ----------- | ------- |
| Quick | every task | `uv run poe check` |
| Full | tasks touching real models (T4, T5, T8) | `uv run poe check && uv run poe heavy` (models placed under `models/` by hand until `vlts models pull` lands, SHA-256 verified) |
| Build | end of milestone | `uv run poe check && uv run poe coverage && uv run poe heavy` |

---

## Execution Plan

```
Phase 1 (foundation):  T1 → T2
Phase 2 (face core):   T3 → T4 → T5
Phase 3 (scene):       T6 → T7
Phase 4 (wiring):      T8   (after M2 is merged into main and main is merged here)
```

---

## Task Breakdown

### T1: Build — mediapipe dependency and typing stubs

**What**: `uv add "mediapipe>=1.3.0"` (runtime dep; `opencv-contrib-python` stays dropped by the override);
`typings/mediapipe/**.pyi` covering only the names in design § face.adapters.
**Where**: `pyproject.toml`, `uv.lock`, `typings/mediapipe/`
**Depends on**: None · **Requirement**: MDL-02 (enabler)
**Done when**:
- [ ] `uv pip list` shows `mediapipe 1.3.0`, `opencv-python`, no `opencv-contrib-python`
- [ ] a pyright-strict probe importing the stubbed names type-checks (kept out of the repo); `uv run poe check` exits 0
**Tests**: none (build) · **Gate**: quick
**Commit**: `build: add mediapipe with minimal typing stubs`

### T2: Shared — landmarks on FaceObservation, point helpers

**What**: move `finite_float32` to `shared.domain.checks`, add `point_count` (used by `Face`, `FaceLandmarks`,
`FaceObservation`); delete `face/domain/arrays.py`; `FaceObservation.landmarks` (SCN-01). (`model_files` is M2's.)
**Where**: `src/vultus/shared/domain/{checks,scene}.py`, `src/vultus/face/domain/{face,prediction}.py`
**Depends on**: None · **Requirement**: SCN-01
**Done when**:
- [ ] Hypothesis: any finite float32 `N × 2` (`N ≥ 1`) accepted; wrong dtype/shape/non-finite/empty rejected; equality
      ignores landmarks; array identity kept (no copy)
- [ ] all existing tests pass unchanged; `uv run poe check` exits 0
**Tests**: unit · **Gate**: quick
**Commit**: `feat(shared): carry face landmarks in the scene and locate model files`

### T3: Face ↔ person association

**What**: `face/domain/association.py` per design (ASC-01..05).
**Depends on**: T2 (none functionally; ordered for a clean tree) · **Requirement**: ASC-01..05
**Done when**:
- [ ] properties: injective both ways; assigned centre inside its person; maximality; `dropped = faces − assigned`;
      empty inputs; cost order matches a brute-force reference on small inputs
- [ ] worked example: two overlapping people, one face inside both → the nearer head anchor wins (identity asserted, L-003)
- [ ] `uv run poe check` exits 0
**Tests**: unit · **Gate**: quick
**Commit**: `feat(face): associate each face with at most one person`

### T4: YuNet face detector

**What**: `face/domain/geometry.py` `detection_size`; `face/adapters/yunet.py` (`YUNET`, `YuNetNet`, `decode_rows`,
`YuNetFaceDetector`, `from_model(path)`); `ScriptedYuNetNet` fake; `FaceDetectorContract` with fake, seam and heavy
subjects; heavy real-model test (skip hint, `VULTUS_FACE_IMAGE`).
**Depends on**: T2 · **Requirement**: FDT-01..06, MDL-01, MDL-03, TST-01, TST-03
**Done when**:
- [ ] `detection_size` properties (longer side ≤ 640, aspect within rounding, identity when small); decode maps a
      scripted 1280 × 720 → 640 × 360 row exactly back (worked example), clamps score, skips NaN / empty rows
- [ ] `setInputSize` called once per distinct size, not per frame (FDT-06)
- [ ] heavy: real YuNet on a uniform frame → no face; with `VULTUS_FACE_IMAGE` → ≥ 1 face; missing file → skip hint
- [ ] `uv run poe check && uv run poe heavy` exit 0
**Tests**: unit + heavy · **Gate**: full
**Commit**: `feat(face): detect faces with YuNet`

### T5: MediaPipe landmarker

**What**: `geometry.py` `landmark_crop`, `CropRegion`, `to_frame`, `centroid_inside`; `face/adapters/landmarks.py`
(`FACE_LANDMARKER`, `LandmarkFitter`, `CroppingFaceLandmarker`, `mediapipe_landmarker`);
`face/adapters/mediapipe_fitter.py`; `ScriptedFitter` fake; `FaceLandmarkerContract` (fake, seam, heavy); MDL-04
subprocess test.
**Depends on**: T1, T4 (shared geometry module, heavy test file) · **Requirement**: LMK-01..06, MDL-02, MDL-04, TST-02, TST-03
**Done when**:
- [ ] crop/mapping properties (crop inside frame, square unless clipped, mapping round-trips), tiny crop → `None` and
      the fitter is never called; off-face fit → `None`; frame image unchanged after a call
- [ ] fitter receives RGB (channel order asserted on a coloured synthetic frame); `close` twice closes once
- [ ] importing `vultus.face.adapters.landmarks` leaves `mediapipe` out of `sys.modules`
- [ ] heavy: uniform frame → `None`; `VULTUS_FACE_IMAGE` → 478 points, centroid in box
- [ ] `uv run poe check && uv run poe heavy` exit 0
**Tests**: unit + heavy · **Gate**: full
**Commit**: `feat(face): fit MediaPipe landmarks on a crop around each face`

### T6: Face stage

**What**: `runtime/application/faces.py` `FaceStage` (SCN-02).
**Depends on**: T3 · **Requirement**: SCN-02, ASC-04
**Done when**:
- [ ] fakes: people order kept, faces attached to the right `track_id`, landmarks only for assigned faces (fake
      landmarker records calls), landmarker `None` → no landmarks, upstream face replaced, `dropped_faces` totals
      across frames
- [ ] `uv run poe check` exits 0
**Tests**: unit · **Gate**: quick
**Commit**: `feat(runtime): attach faces and landmarks to the people in a frame`

### T7: Draw landmarks

**What**: landmark dots in `FrameAnnotator` (SCN-03/04).
**Depends on**: T2 · **Requirement**: SCN-03, SCN-04
**Done when**:
- [ ] exact pixels in track colour at landmark points; out-of-canvas and negative points skipped (no wrap); outside the
      boxes the canvas equals the source image (L-004); source image unchanged; no landmarks → M1 output byte-identical
- [ ] `uv run poe check` exits 0
**Tests**: unit · **Gate**: quick
**Commit**: `feat(output): draw face landmarks`

### T8: Faces in `vlts run` (after M2)

**What**: wire `FaceStage` after M2's person analysis; `--faces/--no-faces` (on), `--landmarks` (opt-in); summary
`faces dropped: K`; assets in M2's catalogue; paths via M2's `model_files`: missing → warning + skip, corrupt → exit 1
(RUN-04).
**Depends on**: T4, T5, T6, T7, M2 on `main` · **Requirement**: RUN-01..05
**Done when**:
- [x] pure decision functions tested (L-002) + one end-to-end `CliRunner` test with fakes; missing model → warning with the
      pull hint, stage skipped; corrupt → exit 1 before the source opens; `--no-faces` loads no face model; landmarks
      only with `--landmarks`
- [ ] manual: `vlts run --source webcam` shows box + landmarks on a face (needs a person at the camera); checked
      instead with `--source image --landmarks` on a real photo; latency measured (YuNet 5.2–5.4 ms/frame,
      landmarks 10.1–11.0 ms/face at 720p)
- [x] `uv run poe check && uv run poe coverage && uv run poe heavy` exit 0 (737 fast, 95.9 %, 69 heavy)
**Tests**: integration · **Gate**: build
**Commit**: `feat(cli): show faces and landmarks in vlts run`

---

## Validation

### Task granularity

| Task | Scope | Status |
| ---- | ----- | ------ |
| T1 | dependency + stubs | ✅ |
| T2 | shared kernel: 1 field, 2 moved helpers, 1 adapter helper | ⚠️ cohesive (all "shared surface M4 needs") |
| T3 | 1 function + 1 value object | ✅ |
| T4 | 1 adapter + its geometry helper + contract | ✅ |
| T5 | 1 adapter (+ its vendor seam) + geometry + contract | ⚠️ cohesive (one port's adapter) |
| T6 | 1 class | ✅ |
| T7 | 1 function in the renderer | ✅ |
| T8 | CLI wiring | ✅ |

### Diagram-definition cross-check

| Task | Depends on (body) | Diagram | Status |
| ---- | ----------------- | ------- | ------ |
| T1 | — | start of phase 1 | ✅ |
| T2 | — | after T1 (phase order) | ✅ |
| T3 | T2 | phase 2 after phase 1 | ✅ |
| T4 | T2 | phase 2 | ✅ |
| T5 | T1, T4 | after T4 | ✅ |
| T6 | T3 | phase 3 after phase 2 | ✅ |
| T7 | T2 | phase 3 | ✅ |
| T8 | T4–T7, M2 | phase 4 | ✅ |

### Test co-location

| Task | Layer | Matrix requires | Task says | Status |
| ---- | ----- | --------------- | --------- | ------ |
| T1 | build config | none | none | ✅ |
| T2 | shared domain + adapter | unit | unit | ✅ |
| T3 | face.domain | unit | unit | ✅ |
| T4 | face.domain + adapters + real | unit + heavy | unit + heavy | ✅ |
| T5 | face.domain + adapters + real | unit + heavy | unit + heavy | ✅ |
| T6 | runtime.application | unit | unit | ✅ |
| T7 | output.adapters | unit | unit | ✅ |
| T8 | cli | integration | integration | ✅ |

Tools: no MCP needed; skill `codex-engenharia` while writing code (owner's global rule).
