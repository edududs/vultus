# M4 — Face & Landmarks Validation (T1–T8)

**Overall M4 verdict (HEAD `cd3832a`)**: **PASS ✅**. All 35 ACs are verified: T1–T7 (30) and T8 (5). Gates:
check 737 passed (exit 0), coverage 95.92 % (exit 0), heavy 69/69 (exit 0) with `VULTUS_FACE_IMAGE` set. Sensor:
30 of 30 T1–T7 faults killed, and 18 of 18 T8 faults killed. Still open: a human `vlts run --source webcam` check of
the box and landmarks on a live face. It is a spec Success Criterion, not an AC, and the image-source manual run
stands in for it. See "T8" at the end.

**Date**: 2026-12-05
**Spec**: `.specs/features/m4-face/spec.md` (35 ACs; RUN-01..05 belong to T8, verified in the "T8" section)
**Diff range**: `2dce6f8..7d4b1c9` (HEAD `7d4b1c91ff3e2f90fa016536d634ee4aaeb32daa`). M4 commits in scope: `9902024` (T1),
`6d54dc2` (T2), `cba04b7` (T3), `71e0ef8` (T4), `41d4a1c` (T5), `cf510a5` (catalogue), `a5db365` (T6), `bbea6af` (T7).
`b5adc9a` merges M2 from `main`; M2 code is out of scope apart from the `cf510a5` edits to `src/vultus/cli/models.py`
and `tests/test_cli_models.py`.
**Verifier**: an independent sub-agent (author ≠ verifier), evidence-or-zero, checked against the spec text.

**Final verdict (iteration 3, HEAD `cb985e0`)**: **PASS for T1–T7**. All 30 T1–T7 ACs are verified. Every gate is
green: check 649 passed, face heavy 11/11, and the full heavy suite was 62/62 at iteration 1. All 30 sensor faults
are killed: M10 now dies, and N01 can no longer be written because `from_model` has no copy of the defaults. One
probe that adds an argument to `from_model` survives. It is recorded as a residual note, not as a gap (see
"Iteration 3"). Full diff range: `2dce6f8..cb985e0`. RUN-01..05: **pending — T8**.

*Iteration 2 verdict (fix `45d59b0`)*: **FAIL (narrow, test strength only)**. Of the 6 ranked gaps, 4
were closed: M06, M12, M18 and M20 are now killed, and the detect-once gap is closed. Two survivors remain. M10 still
survives, because its new test uses an exact 2× downscale, where `INTER_AREA` and `INTER_LINEAR` give the same pixels.
New mutant N01 also survives: `from_model` keeps its own copy of the threshold defaults, and nothing pins that copy.
See "Iteration 2" at the end. RUN-01..05: **pending — T8**.

*Iteration 1 verdict (`7d4b1c9`)*: **FAIL (narrow, test strength only)**. Every gate was green, and by inspection the
source matched every T1–T7 AC. 23 of the 28 distinct faults were killed. Five survived, and each was a value the
spec names that no test pinned:

- the NMS IoU 0.3 of FDT-01;
- the `INTER_AREA` resize of FDT-02;
- the per-axis rescale factors at the detector call site (FDT-02);
- the exact 8 px boundary of LMK-05;
- `num_faces = 1` of LMK-01.

RUN-01..05: **pending — T8**.

---

## Gate Check

| Gate | Command | Exit | Result |
| ---- | ------- | ---- | ------ |
| Quick | `uv run poe check` (format check → ruff → pyright strict → fast tests) | **0** | **642 passed**, 62 deselected (heavy), 18.8 s |
| Coverage | `uv run poe coverage` | **0** | **95.72 %** (floor 87 %). M4 misses: `mediapipe_fitter.py` 0 % (heavy-only vendor seam), `landmarks.py` 71-73 (`mediapipe_landmarker`, heavy-only), `yunet.py` 85 (`from_model`, heavy-only), `geometry.py` 41-42 (`CropRegion` error branch) |
| Heavy, run 1 | `VULTUS_FACE_IMAGE=…/messi.jpg uv run poe heavy` | 1 | 60 passed, **2 failed**: `test_live_sources.py` webcam contract and webcam timestamps ("camera 0 stopped delivering frames"). These are M1 hardware tests, not M4. All 9 face heavy tests passed, 0 skipped |
| Heavy, run 2 (rerun once) | same | **0** | **62 passed**, 0 failed, 0 skipped, 62.2 s |

- M4 adds about 75 fast test items (association 11, yunet 20, landmarks 15, detector contract 4, landmarker contract
  4, face stage 7, annotate +4, scene +9, cli models +1) and 9 heavy items (yunet 2, landmarks 2, detector contract
  3, landmarker contract 2).
- No test was deleted or weakened. `test_cli_models.py:82` now reads each asset's licence instead of the
  hard-coded `"Apache-2.0"`. This is needed because YuNet is MIT, and the assertion is not weaker.
- Skips: none. The `VULTUS_FACE_IMAGE` tests ran against a local photo with one face, which is not committed.

## Task Completion

| Task | Status | Notes |
| ---- | ------ | ----- |
| T1 mediapipe + stubs | ✅ Done | `pyproject.toml`, `uv.lock`, `typings/mediapipe/**`; pyright strict is green over `mediapipe_fitter.py` |
| T2 landmarks on `FaceObservation` | ✅ Done | — |
| T3 association | ✅ Done | — |
| T4 YuNet | ⚠️ Done, weak pins | M06, M10 and M12 survive (FDT-01/02) |
| T5 MediaPipe landmarker | ⚠️ Done, weak pins | M18 and M20 survive (LMK-05, LMK-01) |
| T6 face stage | ✅ Done | "detect once" (SCN-02) has no evidence, low risk |
| T7 draw landmarks | ✅ Done | — |
| `cf510a5` catalogue | ✅ Done | `test_cli_models.py:106-107` — `CATALOGUE.names[1:] == ("yunet", "face-landmarker")` |
| T8 `vlts run` | ⏳ pending — T8 | not in scope |

---

## Spec-Anchored Acceptance Criteria

### P1 Detect faces

| AC | Spec-defined outcome | `file:line` + assertion | Result |
| -- | -------------------- | ----------------------- | ------ |
| FDT-01 | Faces with score ≥ 0.9, after NMS IoU 0.3 | `test_yunet.py:181-188` (heavy) — `all(face.score >= 0.9 …)`. It kills M11h (threshold 0.5) on the real photo. **No test pins NMS 0.3**: M12 survives both fast and heavy. `yunet.py:25-27,85` pass 0.9 / 0.3 / 5000 to `FaceDetectorYN.create`, but only inspection shows it | ❌ GAP (NMS) |
| FDT-02 | Resize to `max(1, round(W·s)) × max(1, round(H·s))` with `INTER_AREA`; x by `W/w'`, y by `H/h'`; ≤ 640 used as is | `test_yunet.py:32-41` (Hypothesis) — `detection_size(...) == expected` (spec formula); `:114-121` — `net.shapes == [(360, 640, 3)]`, box `(200,100,280,220)`; `:124-130` — small frame used as is. **`INTER_AREA` is not asserted** (M10 survives). **Per-axis factors at the call site are not pinned** (M06 survives): every detector test uses a frame whose two factors are equal (1280×720 → 2.0, 2.0) | ⚠️ Partial |
| FDT-03 | Box `(x, y, x+w, y+h)` rescaled and clipped; 5 keypoints rescaled in YuNet order; score clamped to [0, 1] | `test_yunet.py:62-69` — box `== BoundingBox(200,100,280,220)`, keypoints `== reshape(5,2)*2`; `:72-76` — x and y factors differ in `decode_rows`; `:79-85` — clipped `(0,300,80,360)`, keypoint `[-10,320]` kept; `:88-92` — 1.2→1.0, −0.1→0.0 | ✅ PASS |
| FDT-04 | A non-finite row or an empty clipped box is skipped; the other rows are kept | `test_yunet.py:95-108` — NaN box, inf keypoint, NaN score, off-frame, zero width → `[BoundingBox(100,50,140,110)]` | ✅ PASS |
| FDT-05 | A uniform frame gives an empty sequence | `test_yunet.py:142-143` (scripted `None`) — `== []`; `:173-177` (heavy, real) — `== []` | ✅ PASS |
| FDT-06 | Input size reset per size change, not per frame | `test_yunet.py:146-153` — `net.input_sizes == [(640,360),(320,240),(640,360)]` over 5 frames | ✅ PASS |

### P1 Landmarks

| AC | Spec-defined outcome | `file:line` + assertion | Result |
| -- | -------------------- | ----------------------- | ------ |
| LMK-01 | Square of 1.5 × the longer side, centred, clipped; BGR → RGB; MediaPipe with `num_faces = 1` | `test_landmarks.py:44-45` — `landmark_crop(FACE_BOX,…) == CropRegion(75,85,165,175)`; `:48-51` — clipped `(0,0,50,50)`; `:54-71` (Hypothesis) — exact floor/ceil corners; `:123-136` — `crop[1,1] == [0,0,255]`, `crop[0,0] == [255,0,0]` (RGB) and the frame is unchanged. **`num_faces=1` has no evidence** (`mediapipe_fitter.py:18`; M20 survives the heavy suite) | ⚠️ Partial |
| LMK-02 | `(x1 + u·crop_w, y1 + v·crop_h)`, float32 `N × 2`, N = 478 | `test_landmarks.py:90-98` (Hypothesis) — `allclose(points, 75 + u·90, 85 + v·90)`, dtype float32; `:116-120` — `[[111,121],[129,139],[120,130]]`; `:203-215` (heavy) — `points.shape == (478, 2)` | ✅ PASS |
| LMK-03 | No face in the crop → `None` | `test_landmarks.py:139-140` — `is None`; `test_face_landmarker_contract.py:63-64` (heavy) — `is None` | ✅ PASS |
| LMK-04 | The mean of the points outside the face box → `None` | `test_landmarks.py:143-146` — off-face fit `is None`; `:107-110` — edge inclusive | ✅ PASS |
| LMK-05 | Clipped crop < 8 px on either side → `None`, MediaPipe not called | `test_landmarks.py:149-154` — `is None` and `fitter.crops == []`; `:74-84` (Hypothesis) — `(region is None) == (w < 8 or h < 8)`. Hypothesis never draws a crop of exactly 8 px, so `<` → `<=` survives (M18) | ⚠️ Partial (boundary) |
| LMK-06 | `close()` releases once; a second call is a no-op | `test_landmarks.py:157-164` — `fitter.closes == 1` | ✅ PASS |

### P1 Association

| AC | Spec-defined outcome | `file:line` + assertion | Result |
| -- | -------------------- | ----------------------- | ------ |
| ASC-01 | Eligible only when the face centre is inside the person box, edges included | `test_association.py:61-69` (property); `:116-120` — centre on the left edge → `FaceAssignment((0,), 0)` | ✅ PASS |
| ASC-02 | Greedy by `‖c − (cx, y1 + 0.1h)‖ / w`, ties by person then face | `test_association.py:91-95` — `== spec_greedy(...)` (independent reference, `:31-46`); `:108-113` — face inside two boxes goes to the nearer head anchor (`(0, None)`), not the nearer centre; `:131-137` — ties | ✅ PASS |
| ASC-03 | Injective both ways; maximality | `test_association.py:49-58`, `:72-81` | ✅ PASS |
| ASC-04 | `dropped = faces − assigned` | `test_association.py:84-88` | ✅ PASS |
| ASC-05 | No people or no faces → nothing assigned, all dropped | `test_association.py:98-105` — `FaceAssignment((), len(faces))`, `FaceAssignment((None,)*n, 0)` | ✅ PASS |

### P1 Scene and render

| AC | Spec-defined outcome | `file:line` + assertion | Result |
| -- | -------------------- | ----------------------- | ------ |
| SCN-01 | `None` (default) or finite float32 `N×2`, N ≥ 1; else `InvalidValueError`; owned; `==`/hash ignore landmarks | `test_scene.py:99-100` default `None`; `:103-105` — `.landmarks is points`; `:108-121` — 6 rejects; `:124-131` — `==`, equal `hash`, `!=` on box | ✅ PASS |
| SCN-02 | Detect once, associate, fit only assigned faces, same people in the same order, `face = FaceObservation(box, None, landmarks)` or `None`; `dropped_faces` grows | `test_face_stage.py:29-42` — order, track ids, `landmarks is POINTS.points`; `:45-55` — `landmarker.faces == [LEFT_FACE]`, `dropped_faces == 1`; `:58-63` no landmarker; `:66-73` no fit; `:76-85` upstream face replaced; `:95-102` running total `== 3`. "Detect **once**" has no evidence: `ScriptedFaceDetector` does not count calls | ✅ PASS (minor: detect-once unpinned) |
| SCN-03 | Every landmark pixel `(round x, round y)` inside the canvas in the track colour; outside points skipped; frame untouched | `test_annotate.py:121-129` — the canvas equals the M1 drawing plus exactly 3 pixels (L-004 style background comparison); `:132-138` — `-0.6`, `160`, `120`, `-1`, `1e30` skipped (no wrap); `:141-147` frame untouched | ✅ PASS |
| SCN-04 | No landmarks → the face box only (M1) | `test_annotate.py:150-157` — byte-identical to the M1 scene | ✅ PASS |

### P1 Models

| AC | Spec-defined outcome | `file:line` + assertion | Result |
| -- | -------------------- | ----------------------- | ------ |
| MDL-01 | `ModelAsset("yunet", zoo@f12e127…, 8f2383e4…, face_detection_yunet_2023mar.onnx, MIT)` | `test_yunet.py:159-167` — every field compared with the spec literals | ✅ PASS |
| MDL-02 | `ModelAsset("face-landmarker", …float16/1/face_landmarker.task, 64184e22…, face_landmarker.task, Apache-2.0)` | `test_landmarks.py:170-177` | ✅ PASS |
| MDL-03 | Adapters load from a given path, with no lookup of their own | `yunet.py:76-85` `from_model(path)`, `landmarks.py:69-73` `mediapipe_landmarker(model_path)`. Exercised by the heavy tests through `real_models.py:18-24` (`require_model`, M2's API). No adapter imports `model_files` | ✅ PASS (inspection + heavy) |
| MDL-04 | Importing the landmarker module does not import `mediapipe` | `test_landmarks.py:180-185` — the subprocess prints `False` | ✅ PASS |

### P2 Contracts

| AC | Spec-defined outcome | `file:line` + assertion | Result |
| -- | -------------------- | ----------------------- | ------ |
| TST-01 | `FaceDetectorContract` on the fake, YuNet over a scripted net, and real YuNet: boxes inside the frame; uniform → none (real) / the script (fake) | `test_face_detector_contract.py:37-42`, `:45-51` (`== [INSIDE]`), `:54-60` (spilling rows, all clipped in), `:63-70` (heavy, `== []`) | ✅ PASS |
| TST-02 | `FaceLandmarkerContract` on the fake, the cropping landmarker over a scripted fitter, and real MediaPipe: `None` or `FaceLandmarks`; uniform → `None` (real) | `test_face_landmarker_contract.py:28-31`, `:34-38`, `:41-52`, `:55-64` | ✅ PASS |
| TST-03 | A missing model skips with `run: vlts models pull <name>`; a real face only with `VULTUS_FACE_IMAGE` | `tests/face/real_models.py:21-24` — `pytest.skip(str(MissingModelError))`, whose text ends with the hint (`test_model_files.py:88` — `.endswith("run: vlts models pull detector")`); `:29-31` — skip when the variable is unset | ✅ PASS |

### P1 `vlts run`

| AC | Result |
| -- | ------ |
| RUN-01..05 | ⏳ pending — T8 (not implemented; not a FAIL) |

**Status**: ❌ 1 gap (FDT-01 NMS), ⚠️ 3 partial (FDT-02, LMK-01, LMK-05), 1 minor (SCN-02 detect-once). The source
matches the spec in every case, so these are test-strength gaps, not behaviour bugs.

---

## Edge Cases

- [x] A YuNet box past the frame is clipped and its keypoints stay finite outside the frame (`test_yunet.py:79-85`).
- [x] A face on the frame edge: the crop is clipped, not padded, and the mapping uses the clipped origin
  (`test_landmarks.py:48-51`, `:90-98`).
- [x] Two people's boxes contain a face centre: the head anchor decides (`test_association.py:108-113`).
- [x] A frame smaller than 8 px: no fit (`test_landmarks.py:149-154`).
- [x] Landmarks off the canvas are skipped, never wrapped (`test_annotate.py:132-138`; M26 killed).
- [x] An upstream face is replaced by the stage (`test_face_stage.py:76-85`).

---

## Discrimination Sensor

Each mutant was applied to the real file. Only the named test files were run (`-m 'not heavy'` unless marked heavy),
then the file was restored with `git checkout -- <file>`. `git status --short` was clean before the run and after it.
Script: `C:\Users\EDUARD~1\AppData\Local\Temp\claude\s\164327215177\scratchpad\mutate.py`.

| # | AC | File:line | Mutation | Killed? |
| - | -- | --------- | -------- | ------- |
| M01 | ASC-01 | `association.py:45` | `x1 <= x` → `x1 < x` | ✅ `test_association.py:120` |
| M02 | ASC-02 | `association.py:51` | Drop the `HEAD_ANCHOR · height` term | ✅ `:113` |
| M03 | ASC-02 | `association.py:52` | Divide by the person's height instead of its width | ✅ `:95` |
| M04 | ASC-04 | `association.py:40` | `dropped` off by one | ✅ `:88` |
| M05 | FDT-03 | `yunet.py:62` | Swap the keypoints' x/y rescale factors | ✅ `test_yunet.py:76` |
| M06 | FDT-02 | `yunet.py:96` | Swap the x/y factors passed to `decode_rows` by `detect` | ❌ **Survived** |
| M07 | FDT-03 | `yunet.py:63` | No score clamp | ✅ `:92` (`InvalidValueError`) |
| M08 | FDT-03 | `yunet.py:59` | No clip | ✅ `:84` |
| M09 | FDT-06 | `yunet.py:91` | `setInputSize` on every frame | ✅ `:153` |
| M10 | FDT-02 | `yunet.py:90` | `INTER_AREA` → `INTER_LINEAR` | ❌ **Survived** |
| M11 | FDT-01 | `yunet.py:25` | Score threshold 0.9 → 0.5 | ✅ heavy only, `test_yunet.py:188` (fast suite survives) |
| M12 | FDT-01 | `yunet.py:26` | NMS 0.3 → 0.9 | ❌ **Survived** (fast and heavy) |
| M13 | FDT-04 | `yunet.py:52-53` | No non-finite skip | ✅ (`InvalidValueError` on the inf keypoint) |
| M14 | LMK-01 | `landmarks.py:56` | Crop passed as BGR | ✅ `test_landmarks.py:134` |
| M15 | LMK-01 | `geometry.py:14` | Crop scale 1.5 → 1.25 | ✅ `:45` |
| M16 | LMK-02 | `geometry.py:75` | Origin `(y1, x1)` | ✅ `:98` |
| M17 | LMK-04 | `landmarks.py:61` | No centroid check | ✅ `:146` |
| M18 | LMK-05 | `geometry.py:67` | Width `< 8` → `<= 8` | ❌ **Survived** |
| M19 | LMK-06 | `landmarks.py:64` | `close` not idempotent | ✅ `:164` |
| M20 | LMK-01 | `mediapipe_fitter.py:18` | `num_faces=1` → `2` (heavy) | ❌ **Survived** |
| M21 | SCN-01 | `scene.py:22` | Landmarks take part in `==` | ✅ `test_scene.py:129` |
| M22 | SCN-01 | `scene.py:28` | Accept `N = 0` | ✅ `:120` |
| M23 | SCN-02 | `faces.py:27` | `dropped` overwritten instead of accumulated | ✅ `test_face_stage.py:102` |
| M24 | SCN-02 | `faces.py:35` | Landmarks never attached | ✅ `:40` |
| M25 | SCN-03 | `annotate.py:68` | No out-of-canvas filter | ✅ (`IndexError`) |
| M26 | SCN-03 | `annotate.py:67` | `x >= 0` → `x >= -1` (wrap at −1) | ✅ `test_annotate.py:138` |
| M27 | SCN-03 | `annotate.py:66` | `rint` → `floor` | ✅ `:129` |
| M28 | SCN-04 | `annotate.py:39` | Always draw landmarks | ✅ (`TypeError` on `None`) |

**Sensor depth**: expanded (28 distinct faults, plus a heavy rerun of M11 and M12).
**Result**: **23/28 killed**, 5 survived (M06, M10, M12, M18, M20) — ❌.

---

## Code Quality

| Principle | Status |
| --------- | ------ |
| Minimum code / no scope creep | ✅ Detect-every-N, threading, blendshapes and GPU are all absent, as the spec rules out |
| Surgical changes | ✅ The `cf510a5` CLI change is limited to 2 lines plus 1 test |
| Matches patterns (AD-003/004/012) | ✅ `test_architecture.py` is green. The `face.domain` geometry and association import only stdlib, numpy and `shared.domain`. Vendor SDKs (`cv2`, `mediapipe`) appear only in `face/adapters/`. Value objects are frozen with slots, and arrays are owned (`FaceObservation.landmarks is points`) |
| Vocabulary (AD-001) | ✅ "expression" only |
| Spec-anchored outcomes | ⚠️ 5 named spec values are unpinned (see the sensor) |
| Per-layer coverage | ✅ Domain ACs map 1:1 to Hypothesis properties and worked examples; the adapters are tested through their seams plus heavy |
| Every test maps to an AC | ✅ The extra frame-untouched tests (`test_yunet.py:133`, `test_landmarks.py:123`) back AD-012 and NFR-04 |
| Guidelines | `AGENTS.md`, `.specs/STATE.md` AD-010, `.specs/LESSONS.md` (L-001: drive the real call site, which M06 and M10 repeat) |

---

## Fix Plans

### Fix 1 (Major): pin YuNet's thresholds (FDT-01) — M12, M11 fast

- **Root cause**: `SCORE_THRESHOLD`, `NMS_THRESHOLD` and `TOP_K` reach `cv2.FaceDetectorYN.create`
  (`yunet.py:85`), but only a real photo with one face exercises them. That photo cannot tell NMS 0.3 from 0.9.
- **Fix task**: add a heavy test that builds `YuNetFaceDetector.from_model(model_file(YUNET))` and asserts that the
  net's `getScoreThreshold() == 0.9`, `getNMSThreshold() == 0.3` and `getTopK() == 5000`, compared with the spec
  literals, not the constants. Add a fast test that the module constants equal the spec literals.
- **Done when**: M11 and M12 die in the fast or heavy suite.

### Fix 2 (Minor): pin `INTER_AREA` and the per-axis factors at the detector call site (FDT-02) — M10, M06

- **Root cause**: `ScriptedYuNetNet` records only shapes. Every detector-level test uses 1280×720, where the x and
  y factors are both 2.0. This repeats L-001 (the helper is pinned, the call site is not).
- **Fix task**: in `test_yunet.py`:
  1. Make the fake keep the image it receives, run a random 1280×720 frame and assert
     `np.array_equal(image, cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA))`.
  2. Detect on a frame whose factors differ, such as 1000×333 (→ 640×213, factors 1.5625 and 1.5634). Assert the
     exact mapped box and keypoint through `YuNetFaceDetector.detect`.
- **Done when**: M10 and M06 die.

### Fix 3 (Minor): the 8 px boundary of LMK-05 — M18

- **Fix task**: add worked examples to `test_landmarks.py`: a clipped crop of exactly 8 × 8 is fitted (the fitter
  is called once), and 7 × 8 and 8 × 7 return `None` without calling the fitter.
- **Done when**: M18 dies.

### Fix 4 (Minor): `num_faces = 1` (LMK-01) — M20

- **Fix task**: extract the options builder in `mediapipe_fitter.py` (`_options(path) -> FaceLandmarkerOptions`)
  and add a heavy test asserting `num_faces == 1` and `running_mode == IMAGE`. Alternatively, add a heavy check on
  a two-face crop, if a non-personal synthetic image can be found.
- **Done when**: M20 dies.

### Fix 5 (Cosmetic): "detect once" (SCN-02)

- **Fix task**: give `ScriptedFaceDetector` a `calls` counter and assert `== 1` per `attach` in
  `test_face_stage.py`.

---

## Requirement Traceability Update

| Requirement | Previous | New |
| ----------- | -------- | --- |
| FDT-03..06 | Pending | ✅ Verified |
| FDT-01, FDT-02 | Pending | ❌ Needs fix (Fix 1, Fix 2) |
| LMK-02..04, LMK-06 | Pending | ✅ Verified |
| LMK-01, LMK-05 | Pending | ❌ Needs fix (Fix 4, Fix 3) |
| ASC-01..05 | Pending | ✅ Verified |
| SCN-01..04 | Pending | ✅ Verified (Fix 5 cosmetic) |
| MDL-01..04 | Pending | ✅ Verified |
| TST-01..03 | Pending | ✅ Verified |
| RUN-01..05 | Pending (after M2) | ⏳ pending — T8 |

---

## Summary

**Overall**: ❌ Not ready. The gaps are narrow and in tests only.

**Spec-anchored check**: 25/30 T1–T7 ACs fully pinned. 1 has a gap (FDT-01 NMS) and 4 are partial
(FDT-02, LMK-01, LMK-05, SCN-02).
**Sensor**: 23/28 killed.
**Gate**: check 642 passed (exit 0) · coverage 95.72 % (exit 0) · heavy 62/62 on rerun (run 1 had 2 M1 webcam
failures).

**What works**: association, decoding, clipping, clamping, the input-size reset, the crop, mapping and sanity check,
idempotent close, scene equality and ownership, the face stage, landmark drawing, the pinned assets, the lazy
mediapipe import, and the contracts.

**Next steps**: Fix 1–4, then re-verify (iteration 1 of 3). Fix 5 is optional.

---

## Iteration 2 — re-verification of fix `45d59b0`

**Diff range**: `7d4b1c9..45d59b0`, which is "test(face): pin the YuNet settings, resize, per-axis mapping, crop floor
and one-face options". It adds `yunet_net(path, …)` (`yunet.py:100`) and `landmarker_options(path)`
(`mediapipe_fitter.py:11`), new tests, `ScriptedYuNetNet.images`, `ScriptedFaceDetector.calls`, and 2 stub
attributes. No existing test was deleted or weakened.

### Gates

| Gate | Command | Exit | Result |
| ---- | ------- | ---- | ------ |
| Quick | `uv run poe check` | **0** | **649 passed** (+7), 64 deselected |
| Heavy, face only | `VULTUS_FACE_IMAGE=…/messi.jpg uv run pytest -m heavy tests/face` | **0** | **11 passed** (+2), 0 skipped |

### Ranked gaps re-checked

| Gap | New evidence | Mutant | Result |
| --- | ------------ | ------ | ------ |
| 1. FDT-01 thresholds | `test_yunet.py:186` — `(SCORE_THRESHOLD, NMS_THRESHOLD, TOP_K) == (0.9, 0.3, 5000)`; `:208-213` (heavy) — `yunet_net(...)`: `getScoreThreshold() ≈ 0.9`, `getNMSThreshold() ≈ 0.3`, `getTopK() == 5000` | M11, M11h, M12, M12h killed; N02h and N03h (swapped arguments) killed; **N01 / N01h survive** | ⚠️ Mostly closed. The production entry point `from_model` (`yunet.py:76-85`) keeps its own copy of the defaults (`:80-82`), and only `yunet_net` is read back |
| 2. FDT-02 `INTER_AREA` | `test_yunet.py:133-139` — `net.images[0] == cv2.resize(image, (640, 360), INTER_AREA)` | **M10 survives** | ❌ Open. The test uses a 1280×720 → 640×360 exact 2× downscale, where `INTER_AREA` and `INTER_LINEAR` give identical pixels. The Verifier checked this: equal at 1280×720, different at 1000×333 and 1920×1080. The assertion holds for either interpolation |
| 3. FDT-02 per-axis factors | `test_yunet.py:142-151` — a 1000×333 frame, `shapes == [(213, 640, 3)]`, x by 1000/640 and y by 333/213 checked separately | M06 killed (`:149`) | ✅ Closed |
| 4. LMK-05 boundary | `test_landmarks.py:149-160` — 8×8 fitted, 7×8 and 8×7 → `None`, `len(fitter.crops) == int(fitted)` | M18, N04 (height `<=`) and N05 (`MIN_CROP_SIDE = 7`) killed | ✅ Closed |
| 5. LMK-01 one face, still image | `test_landmarks.py:205-214` (heavy) — `landmarker_options(...)`: `num_faces == 1`, `running_mode is IMAGE`; `MediaPipeFitter` builds from it (`mediapipe_fitter.py:24`) | M20 and N06h (VIDEO) killed | ✅ Closed |
| 6. SCN-02 detect once | `test_face_stage.py:105-112` — two `attach` calls → `detector.calls == 2` | N07 (a second detect per frame) killed | ✅ Closed |

### Sensor, iteration 2

| # | AC | File:line | Mutation | Killed? |
| - | -- | --------- | -------- | ------- |
| M06 | FDT-02 | `yunet.py:96` | Swap the x/y factors passed by `detect` | ✅ `test_yunet.py:149` |
| M10 | FDT-02 | `yunet.py:90` | `INTER_AREA` → `INTER_LINEAR` | ❌ **Survived** |
| M11 | FDT-01 | `yunet.py:25` | Score 0.9 → 0.5 | ✅ fast `:187`, heavy `:211` |
| M12 | FDT-01 | `yunet.py:26` | NMS 0.3 → 0.9 | ✅ fast `:187`, heavy `:212` |
| M18 | LMK-05 | `geometry.py:67` | Width `<` → `<=` | ✅ `test_landmarks.py:159` |
| M20 | LMK-01 | `mediapipe_fitter.py:16` | `num_faces` 1 → 2 (heavy) | ✅ `:213` |
| N01 | FDT-01 | `yunet.py:81` | `from_model` default NMS → 0.9 (fast and heavy) | ❌ **Survived** |
| N02h | FDT-01 | `yunet.py:85` | `from_model` swaps the score and NMS values it passes on (heavy) | ✅ `test_yunet.py:231` (real photo) |
| N03h | FDT-01 | `yunet.py:108` | `create(...)` gets the score and NMS swapped (heavy) | ✅ `:211` |
| N04 | LMK-05 | `geometry.py:67` | Height `<` → `<=` | ✅ `test_landmarks.py:159` |
| N05 | LMK-05 | `geometry.py:17` | `MIN_CROP_SIDE` 8 → 7 | ✅ `:159` |
| N06h | LMK-01 | `mediapipe_fitter.py:15` | Running mode IMAGE → VIDEO (heavy) | ✅ `:214` |
| N07 | SCN-02 | `faces.py:25` | A second `detect` per `attach` | ✅ `test_face_stage.py:112` |
| N08 | FDT-02 | `yunet.py:89` | Never resize | ✅ `test_yunet.py:128` |

**Result**: 12 of the 14 faults are killed; M10 and N01 survive. Across all 30 distinct faults in iterations 1 and 2,
28 are killed. Each mutant was restored with `git checkout -- <file>`. `src/`, `tests/` and `typings/` were clean
before the run and after it.

### Fix plans, iteration 2

#### Fix 2b (Minor): make the `INTER_AREA` test discriminating (FDT-02) — M10

- **Root cause**: an exact 2× downscale makes `INTER_LINEAR` and `INTER_AREA` give the same pixels, so this input
  cannot tell them apart.
- **Fix task**: in `test_yunet.py:133-139`, use a frame whose scale is not an integer, such as 1000×333 → 640×213, or a
  3× scale such as 1920×1080. Add `assert not np.array_equal(expected, cv2.resize(..., INTER_LINEAR))` as a guard,
  so the input is shown to separate the two.
- **Done when**: M10 dies.

#### Fix 1b (Minor): one source for the YuNet settings on the production path (FDT-01) — N01

- **Root cause**: `from_model` (`yunet.py:76-85`) repeats the defaults that `yunet_net` (`:100-108`) has. The heavy
  read-back covers only `yunet_net`, so `from_model`'s copy is unpinned. T8 will build the detector through
  `from_model`.
- **Fix task**: pick one of these:
  - Drop the threshold parameters from `from_model`, so it calls `cls(yunet_net(path))`. This is the simplest
    option (KISS/YAGNI, and nothing else passes them).
  - Have `from_model` accept the built net.
  - Point the heavy read-back at the object `from_model` builds.
- **Done when**: N01 cannot be expressed, or it dies.

### Requirement traceability, iteration 2

| Requirement | Iteration 1 | Iteration 2 |
| ----------- | ----------- | ----------- |
| FDT-01 | ❌ Needs fix | ⚠️ Needs fix (Fix 1b) |
| FDT-02 | ❌ Needs fix | ❌ Needs fix (Fix 2b) |
| LMK-01, LMK-05 | ❌ Needs fix | ✅ Verified |
| SCN-02 | ✅ (minor gap) | ✅ Verified |
| all other T1–T7 ACs | ✅ Verified | ✅ Verified |
| RUN-01..05 | ⏳ | ⏳ pending — T8 |

**Iteration 2 summary**: ❌ FAIL (narrow). 28 of 30 T1–T7 ACs are verified; FDT-01 and FDT-02 have one test-strength
gap each. Sensor: 12 of 14 killed this round. Gates: check 649 passed (exit 0), face heavy 11/11 (exit 0). Next:
Fix 1b and Fix 2b, then re-verify (iteration 3 of 3).

---

## Iteration 3 — re-verification of fix `cb985e0` (final)

**Diff range**: `45d59b0..cb985e0`, which is "test(face): tell INTER_AREA from INTER_LINEAR and keep the YuNet
thresholds in one place". `YuNetFaceDetector.from_model(path)` is now `cls(yunet_net(path))` (`yunet.py:76-79`).
The resize test uses a 1000×333 frame, detected at 640×213, and first asserts that the input separates the two
interpolations (`test_yunet.py:133-144`). No test was deleted or weakened.

### Gates

| Gate | Command | Exit | Result |
| ---- | ------- | ---- | ------ |
| Quick | `uv run poe check` | **0** | **649 passed**, 64 deselected |
| Heavy, face only | `VULTUS_FACE_IMAGE=…/messi.jpg uv run pytest -m heavy tests/face` | **0** | **11 passed**, 0 skipped |

### Remaining gaps re-checked

| Gap | New evidence | Mutants | Result |
| --- | ------------ | ------- | ------ |
| 2b. FDT-02 `INTER_AREA` | `test_yunet.py:139` — `assert not np.array_equal(area, linear)` (the guard); `:144` — `net.images[0] == area` on 1000×333 | M10 (`INTER_LINEAR`) and M10b (`INTER_NEAREST`) killed at `:144` | ✅ Closed |
| 1b. FDT-01 one source for the thresholds | `yunet.py:76-79` — `from_model(path)` → `cls(yunet_net(path))`; `cv2.FaceDetectorYN.create` appears only at `yunet.py:102`; fast `test_yunet.py:192` pins the constants; heavy `:213-217` reads them back from `yunet_net` | N01 can no longer be written (the duplicated default is gone). M11, M11h, M12, M12h and N03h still killed. P02h (`from_model` passes `score_threshold=0.5`) killed by the real photo at `:236` | ✅ Closed |

**Bypass check (could anything get around `yunet_net`?)**:
- `src/` has one call to `cv2.FaceDetectorYN.create` (`yunet.py:102`) and one production builder (`from_model`),
  which calls `yunet_net(path)` with no overrides.
- A direct `create(path, "", (1, 1))` with OpenCV's own defaults would behave the same. The Verifier read them back
  on the pinned model: 0.9, 0.3, 5000.
- **Residual note (not a gap)**: probe P01 inserts a new literal override, `from_model` →
  `yunet_net(path, nms_threshold=0.9)`. It survives both fast and heavy, because the heavy read-back targets
  `yunet_net` and not the object `from_model` builds. This is code insertion, outside the standard operator set
  (relational, constant, statement deletion, argument swap), and every existing literal is pinned. It is non-blocking.
  To close it anyway, point `test_yunet.py:213` at the net that `from_model` builds; that needs a small public
  accessor.

### Sensor, iteration 3

| # | AC | File:line | Mutation | Killed? |
| - | -- | --------- | -------- | ------- |
| M10 | FDT-02 | `yunet.py:84` | `INTER_AREA` → `INTER_LINEAR` | ✅ `test_yunet.py:144` |
| M10b | FDT-02 | `yunet.py:84` | `INTER_AREA` → `INTER_NEAREST` | ✅ `:144` |
| M11 / M11h | FDT-01 | `yunet.py:25` | Score 0.9 → 0.5 | ✅ fast `:192`, heavy `:216` |
| M12 / M12h | FDT-01 | `yunet.py:26` | NMS 0.3 → 0.9 | ✅ fast `:192`, heavy `:217` |
| N01 | FDT-01 | — | `from_model` duplicate default | n/a: cannot be written any more |
| N03h | FDT-01 | `yunet.py:102` | Score and NMS swapped in `create` | ✅ `:216` |
| P02h | FDT-01 | `yunet.py:79` | `from_model` overrides the score to 0.5 (insertion probe) | ✅ `:236` |
| P01 / P01h | FDT-01 | `yunet.py:79` | `from_model` overrides NMS to 0.9 (insertion probe) | ⚪ Survived (residual note, see above) |

**Result**: every standard mutant is killed: 30 of the 30 distinct faults across iterations 1–3 (N01 removed by
construction). Each mutant was restored with `git checkout -- <file>`. `src/`, `tests/` and `typings/` were clean
before the run and after it.

### Requirement traceability, final (T1–T7)

| Requirement | Status |
| ----------- | ------ |
| FDT-01..06 | ✅ Verified |
| LMK-01..06 | ✅ Verified |
| ASC-01..05 | ✅ Verified |
| SCN-01..04 | ✅ Verified |
| MDL-01..04 | ✅ Verified |
| TST-01..03 | ✅ Verified |
| RUN-01..05 | ⏳ pending — T8 |

**Final summary**: ✅ PASS for T1–T7. 30 of 30 ACs verified. Sensor: 30 of 30 standard faults killed, plus one
non-blocking insertion-probe note (P01). Gates: check 649 passed (exit 0), face heavy 11/11 (exit 0), full heavy
62/62 (iteration 1, rerun). The fix loop closed in 3 iterations. T8 must re-run the build gate
(`poe check && poe coverage && poe heavy`) and verify RUN-01..05.

---

## T8 — Faces in `vlts run` (RUN-01..05)

**Diff range**: `b729e27..cd3832a`. `b729e27` merges `main` (M2 complete); `cd3832a` is "feat(cli): show faces and
landmarks in vlts run". Files:
- `src/vultus/cli/run.py`: the seams, the `face_stage` decision and the options.
- `src/vultus/runtime/application/faces.py`: `with_faces`.
- `tests/test_cli_run_faces.py`: new, 17 tests.
- `tests/test_cli_doctor.py`: the heavy models line now expects every catalogued asset.

No test was deleted. The `test_cli_doctor.py` change follows the larger catalogue (`cf510a5`) and is not a
weakening.

### Gates (build gate: `poe check && poe coverage && poe heavy`)

| Gate | Exit | Result |
| ---- | ---- | ------ |
| `uv run poe check` | **0** | **737 passed**, 69 deselected |
| `uv run poe coverage` | **0** | **95.92 %** (floor 87 %); `cli/run.py` 99 %. It misses lines 88 and 93: the bodies of the real seams `open_face_detector` and `open_face_landmarker`, which the heavy and manual runs cover |
| `VULTUS_FACE_IMAGE=…/messi.jpg uv run poe heavy` | **0** | **69 passed**, 0 failed, 0 skipped (77 s) |

### Spec-Anchored Acceptance Criteria

| AC | Spec-defined outcome | `file:line` + assertion | Result |
| -- | -------------------- | ----------------------- | ------ |
| RUN-01 | With person detection on and default options, each frame passes through the face stage with YuNet and **no** landmarker | `test_cli_run_faces.py:88-101` — `models.opened == [YUNET.filename]`, `person.face.box == FACE.box`, `landmarks is None`; `:186-195` — `with_faces` gives the same frame index, timestamp, track and box, plus the face; `:233-248` (end to end, golden video) — exit 0, the face-box edge in the track colour in the recording at `[70, 125]`. Wiring: `run.py:147-154` (`people=analyze is not empty_analysis`, `with_faces`), `faces.py:39-48` | ✅ PASS |
| RUN-02 | `--landmarks` also fits with MediaPipe | `test_cli_run_faces.py:104-118` — opened `[yunet, face_landmarker.task]`, `landmarks is not None`, `fitter.closes == 1` after the stack (0 inside it); `:262-271` (end to end) — no crops without the flag, 30 crops with it, closed once | ✅ PASS |
| RUN-03 | `--no-faces` loads no face model and the analysis is M2's | `test_cli_run_faces.py:121-134` — with corrupt face models, `stage is None` and no log; `:198-199` — `with_faces(scene_of, None) is scene_of` (M2's analysis itself); `:274-284` (end to end) — exit 0 with corrupt models present, no `faces dropped`, no warning | ✅ PASS |
| RUN-04 | Missing model: a warning ending with `run: vlts models pull <name>`, that stage skipped (YuNet missing → no face stage; landmarker missing with `--landmarks` → faces without landmarks), run continues. Corrupt: `vlts: error: …`, exit 1 before the source opens | `test_cli_run_faces.py:137-145` — one record, `.endswith("run: vlts models pull yunet")`, `stage is None`; `:148-163` — one record ending with the `face-landmarker` hint, faces kept, `landmarks is None`; `:166-180` — `CorruptModelError` matching `…pull <name>$` for both models; `:287-294` (end to end) — exit 0, exactly one warning ending with the YuNet hint; `:297-315` (end to end) — exit 1, `stderr.startswith("vlts: error: model yunet")`, ends with the hint, `VideoFileSource` never called. Wiring: `run.py:103-117`, `:155` (the source opens after the stage), `:167-169` | ✅ PASS |
| RUN-05 | When the stage ran, the summary ends with `  faces dropped: K` (running total) | `test_cli_run_faces.py:242` — `stdout.endswith("  faces dropped: 0\n")`; `:259` — `endswith("  faces dropped: 30\n")` (one stray face per frame over 30 frames, so a running total); `:283`, `:293` — no suffix without a stage. `run.py:173` | ✅ PASS |
| MDL-04 (re-check through the CLI) | `vlts run --help` does not import mediapipe | `test_cli_run_faces.py:318-326` — the subprocess prints `False` | ✅ PASS |

**Notes (not gaps)**:
- With `--no-detect`, or a missing person model, no face model is loaded and no face count is printed
  (`run.py:150`). RUN-01 is stated "with person detection on", and faces without people would all be dropped
  (ASC-05), so this matches the spec. The missing-person-model warning comes from M2.
- The live-webcam visual check (Success Criteria) is left to a human. The author's manual run on a real photo
  (`--source image --landmarks --record`) and the heavy suite cover the real-model path.

### Discrimination Sensor (T8)

Each mutant was run against `tests/test_cli_run_faces.py` and then restored with `git checkout -- <file>` (HEAD
`cd3832a`). `src/`, `tests/` and `typings/` were clean before and after; `git status --short` was empty at the end.

| # | AC | File:line | Mutation | Killed? |
| - | -- | --------- | -------- | ------- |
| T01 | RUN-01 | `run.py:150` | `people=` inverted | ✅ `:242` |
| T02 | RUN-03 | `run.py:103` | `faces and people` → `faces or people` | ✅ `:121-134` (corrupt model opened) |
| T03 | RUN-02 | `run.py:117` | Landmarker not closed through the stack | ✅ `:118` |
| T04 | RUN-04 | `run.py:107` | Corrupt YuNet treated as missing (`except VultusError`) | ✅ `:179` |
| T05 | RUN-04 | `run.py:114` | Corrupt landmarker treated as missing | ✅ `:179` |
| T06 | RUN-04 | `run.py:147-155` | Source opened before the face stage | ✅ `:315` |
| T07 | RUN-05 | `run.py:173` | Suffix omitted | ✅ `:242` |
| T08 | RUN-05 | `run.py:173` | Count miscounted (`min(K, 1)`) | ✅ `:259` |
| T09 | RUN-05 | `run.py:173` | Suffix printed without a stage | ✅ `:283` |
| T10 | RUN-02 | `run.py:110` | Landmarker built without `--landmarks` | ✅ `:97` |
| T11 | RUN-01 | `faces.py:43` | `with_faces` ignores the stage | ✅ `:194` |
| T12 | RUN-01 | `faces.py:48` | The stage's people discarded | ✅ `:194` |
| T13 | RUN-04 | `run.py:108` | Missing-YuNet warning downgraded to debug | ✅ `:144` |
| T14 | RUN-04 | `run.py:115-116` | Missing landmarker drops the whole stage | ✅ `:157` |
| T15 | RUN-01 | `run.py:136` | `--faces` off by default | ✅ `:242` |
| T16 | RUN-02 | `run.py:137-139` | `--landmarks` on by default | ✅ `:268` |
| T17 | MDL-04 | `run.py:20` | `import mediapipe` eagerly in the CLI | ✅ `:326` |
| T18 | RUN-04 | `run.py:106` | YuNet path used without `require_model` (no missing/corrupt check) | ✅ `:137-145` |

**Result**: **18/18 killed** — ✅.

### Code Quality (T8)

| Check | Status |
| ----- | ------ |
| Composition root holds wiring only (AD-003) | ✅ `face_stage` is a pure decision in `cli/` behind two seams (L-002); `with_faces` lives in `runtime.application`; `test_architecture.py` is green |
| One model-file rule (project-master ruling) | ✅ `require_model` from M2's `shared/adapters/model_files.py`; M4 adds no lookup of its own |
| Minimum code / surgical | ✅ The changes to `run.py` add to it and change nothing that was there; nothing beyond RUN-01..05 |
| Lessons applied | ✅ L-001 (the end-to-end run drives the real call site with fakes behind seams) and L-002 (pure decision plus one end-to-end wiring test) |

### Requirement Traceability, final

| Requirement | Status |
| ----------- | ------ |
| FDT-01..06, LMK-01..06, ASC-01..05, SCN-01..04, MDL-01..04, TST-01..03 | ✅ Verified (iterations 1–3) |
| RUN-01..05 | ✅ Verified (T8) |

**T8 summary**: ✅ PASS. 5 of 5 RUN ACs verified, sensor 18/18, build gate green (737 fast, 95.92 %, 69 heavy).
**M4 overall**: ✅ PASS. 35 of 35 ACs. Outstanding: the human webcam UAT.
