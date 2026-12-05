# M4 — Face & Landmarks Specification

**Brief**: `brief.md` (binding) · **Project**: FR-06, NFR-01/03/04/06/07 · **Decisions**: AD-002, AD-003, AD-004,
AD-005/006 (YuNet on OpenCV DNN and MediaPipe on its own runtime are the named exceptions), AD-007, AD-010, AD-012.

## Problem Statement

Vultus finds people (M2) but not their faces. M6 needs, for every tracked person turned to the camera, one face box
in frame pixels (the expression model crops it: square, 1.25 × the longer side, replicate border, not aligned — M5
model card), and FR-06 wants the face's landmarks shown on screen. Faces must be tied to the right person, at most
one face per person, without breaking the 33 ms frame budget more than the measurements below say it will.

## Goals

- [ ] A `FaceDetector` (YuNet) and a `FaceLandmarker` (MediaPipe Face Landmarker) behind the existing ports, with
      pinned `ModelAsset`s and contract suites run against fakes and the real adapters.
- [ ] A pure, property-tested face ↔ person association.
- [ ] Face boxes and landmarks on screen in `vlts run` (wiring is the last task, after M2 lands on `main`).
- [ ] Measured per-face latency reported at checkpoint 2.

## Out of Scope

| Feature | Reason |
| ------- | ------ |
| Expression classification, face cropping for the classifier | M6 (`ExpressionClassifier` port; crop policy in the M5 model card) |
| Face alignment from keypoints | The M5 model is trained unaligned |
| Blendshapes, 3-D landmarks (`z`), head pose / transformation matrices | Not needed by FR-06; `FaceLandmarks` is `N × 2` |
| GPU inference for YuNet / MediaPipe | `opencv-python` has no CUDA DNN; the MediaPipe Windows wheel has GPU disabled (spike) |
| Faces without a person box | Brief: unmatched faces are dropped and counted |
| Detect-every-N / threading / tracking-mode landmarks, silencing MediaPipe's stderr | AD-007: measure first; R1 owns optimisation |
| `vlts models pull` | M2 (FR-10); M4 only declares its assets |
| Committing face images or model files | AD-002, NFR-04 |

---

## Assumptions & Open Questions

| Assumption / decision | Chosen default | Rationale | Confirmed? |
| --------------------- | -------------- | --------- | ---------- |
| Landmarker strategy | Crop around each YuNet box (square, 1.5 × longer side, clipped to the frame) and map the points back; one call per associated face | Spike: full-frame MediaPipe found 0/82 faces on a group photo, 0/1 on a 62 px face and 1/3 even at 300 px faces; the crop strategy fitted 4/4 | n (checkpoint 1) |
| Which faces get landmarks | Only faces associated with a person | Unmatched faces are dropped anyway; ~10 ms per call (spike) | n |
| YuNet input size | Frame scaled down so its longer side is ≤ 640 px; boxes and keypoints scaled back to frame pixels | Spike: 6.1 ms at 640 vs 18.7 ms at 1280 × 720; faces down to ~17 px still found | n |
| YuNet thresholds | score 0.9, NMS 0.3, top-k 5000 | opencv_zoo defaults (the model authors' values) | n |
| Association rule | Eligible pair = face centre inside the person box; cost = distance from the face centre to the person's head anchor `(centre x, y1 + 0.1 · height)` divided by the person box width; greedy by ascending cost, ties by person index then face index | The brief's "e.g. best overlap" is degenerate when a face lies inside two boxes (overlap 1.0 for both); the head anchor prefers the person whose head the face is | n |
| Landmark sanity check | A fit is accepted only when the mean of its points lies inside the YuNet face box | The crop may contain a second face; MediaPipe (`num_faces = 1`) could fit the neighbour | n |
| Landmarks in the scene | Additive shared change: `FaceObservation.landmarks: NDArray[np.float32] \| None = None`, `N × 2` pixel coordinates, excluded from `==`/hash, owned (AD-012) | FR-06 display needs them in `SceneAnalysis`; `shared` must not import `face` types | n (proposed, brief) |
| Unmatched-face count | Running total kept by the face stage; `vlts run` prints `faces dropped: K` in its summary when the face stage ran | "dropped and counted" needs a visible counter; no event schema exists before M6 | n |
| Missing model file | Adapters load from a given model path; resolving the path and the missing check use M2's `model_files` API (T8). Missing → a warning with `run: vlts models pull <name>` and that stage is skipped (the run continues); corrupt / mismatched → exit 1 | Project master ruling: one rule project-wide | y |
| Missing-model helper location | Owned by M2 (`shared/adapters/model_files.py`, incl. `MissingModelError`); M4 does not create it and uses it only in T8 | Project master ruling | y |
| Landmarks on/off | Landmarks **opt-in**: `--landmarks` (default off); faces on by default, `--no-faces` to skip them | Project master ruling (NFR-01, AD-007): 10–11 ms/face on CPU alone breaks the budget and the M5 model is unaligned; R1 owns landmark speed and MediaPipe's stderr noise | y |
| Heavy tests with a real face | Opt-in: `VULTUS_FACE_IMAGE=<path to a local image with one frontal face>`; skipped when unset | No images of real people in the repo; still a discriminating real check | n |

**Open questions:** none — all resolved or logged above. Checkpoint 1 approved by the project master (2026-12-05):
(a) `FaceObservation.landmarks`, (c) head-anchor association and (d) the `mediapipe` dependency accepted as proposed.

---

## User Stories

### P1: Detect faces ⭐ MVP

**User Story**: As the pipeline, I want every face in a frame as a `Face` in frame pixel coordinates so that M6 can
crop and classify it.

**Acceptance Criteria**:

1. **FDT-01** WHEN a frame is passed to the YuNet `FaceDetector` THEN it SHALL return one `Face` per detection with
   `score ≥ 0.9`, after NMS (IoU 0.3).
2. **FDT-02** WHEN YuNet runs on a `W × H` frame whose longer side exceeds 640 px THEN the frame SHALL be resized
   (`INTER_AREA`) to `w' = max(1, round(W · s)) × h' = max(1, round(H · s))` with `s = 640 / max(W, H)`, and every
   x coordinate SHALL be multiplied by `W / w'` and every y by `H / h'`, so outputs are in the original frame's
   pixels; a frame with longer side ≤ 640 SHALL be used as is (factors 1).
3. **FDT-03** WHEN a raw detection row `[x, y, w, h, 10 keypoint coords, score]` is decoded THEN the box SHALL be
   `(x, y, x + w, y + h)` rescaled (FDT-02) and clipped to the frame, the 5 keypoints SHALL be rescaled and keep
   YuNet's order (right eye, left eye, nose tip, right mouth corner, left mouth corner), and the score SHALL be
   clamped to `[0, 1]`.
4. **FDT-04** WHEN a row has a non-finite value, or its clipped box is empty THEN that row SHALL be skipped (the
   other rows are still returned).
5. **FDT-05** WHEN the frame holds no face (e.g. a uniform synthetic frame) THEN `detect` SHALL return an empty
   sequence.
6. **FDT-06** WHEN frames of different sizes are passed to the same detector THEN each SHALL be detected at its
   own size (input size reset per size change, not per frame).

**Independent Test**: the detector over a scripted net returns exactly the decoded, rescaled faces; the real YuNet
returns nothing on a uniform frame and ≥ 1 face on `VULTUS_FACE_IMAGE`.

---

### P1: Fit landmarks to a face ⭐ MVP

**User Story**: As the display, I want a face's landmarks in frame pixels so that FR-06 can draw them.

**Acceptance Criteria**:

1. **LMK-01** WHEN `landmarks(frame, face)` is called THEN the adapter SHALL crop the square centred on the face box
   centre with side `1.5 × max(width, height)`, clipped to the frame, convert it BGR → RGB and fit it with MediaPipe
   (`num_faces = 1`).
2. **LMK-02** WHEN MediaPipe returns a fit THEN every normalised point `(u, v)` SHALL map to frame pixels as
   `(x1 + u · crop_width, y1 + v · crop_height)` of the clipped crop, returned as a `FaceLandmarks` (float32
   `N × 2`, `N = 478` for the pinned model).
3. **LMK-03** WHEN MediaPipe finds no face in the crop THEN `landmarks` SHALL return `None`.
4. **LMK-04** WHEN the mean of the mapped points lies outside the face box THEN `landmarks` SHALL return `None`
   (it fitted another face).
5. **LMK-05** WHEN the clipped crop is smaller than 8 px on either side THEN `landmarks` SHALL return `None`
   without calling MediaPipe.
6. **LMK-06** WHEN the landmarker is closed THEN `close()` SHALL release MediaPipe once; a second `close()` SHALL
   be a no-op.

**Independent Test**: the landmarker over a scripted fitter maps points exactly and rejects off-face fits; the real
one returns `None` on a uniform frame and 478 points inside the face box on `VULTUS_FACE_IMAGE`.

---

### P1: Tie faces to people ⭐ MVP

**User Story**: As the pipeline, I want each face assigned to at most one person so that a person's expression is
read from their own face.

**Acceptance Criteria**:

1. **ASC-01** WHEN people boxes and face boxes are associated THEN a (person, face) pair SHALL be eligible only when
   the face box centre lies inside the person box (edges inclusive).
2. **ASC-02** WHEN pairs are eligible THEN they SHALL be chosen greedily by ascending cost
   `‖face centre − (person centre x, person y1 + 0.1 · person height)‖ / person width`, ties broken by lower person
   index then lower face index, skipping any pair whose person or face is already chosen.
3. **ASC-03** WHEN the association is done THEN each person SHALL have at most one face, each face SHALL belong to
   at most one person, and no unmatched face SHALL have its centre inside an unmatched person's box (maximality).
4. **ASC-04** WHEN a face is not chosen THEN it SHALL be counted as dropped: `dropped = faces − assigned`.
5. **ASC-05** WHEN there are no people or no faces THEN nothing SHALL be assigned and every face SHALL be dropped.

**Independent Test**: Hypothesis properties ASC-01..05 over random boxes; worked examples (two overlapping people,
face inside both boxes → goes to the person whose head anchor is nearer).

---

### P1: Faces and landmarks in the scene ⭐ MVP

**User Story**: As the user, I want to see each person's face box and landmarks in the live window and the recording.

**Acceptance Criteria**:

1. **SCN-01** WHEN a `FaceObservation` is built THEN it SHALL accept `landmarks=None` (default) or a finite float32
   `N × 2` array with `N ≥ 1`, and raise `InvalidValueError` otherwise; the array is owned, not copied (AD-012);
   two observations that differ only in `landmarks` compare equal.
2. **SCN-02** WHEN the face stage runs on a frame with `people` THEN it SHALL detect faces once, associate them
   (ASC), fit landmarks only for assigned faces (when a landmarker is configured), and return the same people in the
   same order, each with `face = FaceObservation(face.box, None, landmarks)` or `None` when unassigned; its running
   `dropped_faces` total SHALL grow by ASC-04's count.
3. **SCN-03** WHEN a `SceneAnalysis` person has a face with landmarks THEN the renderer SHALL set every landmark pixel
   `(round(x), round(y))` inside the canvas to the person's track colour; points outside the canvas are skipped;
   the frame's own image is never modified.
4. **SCN-04** WHEN the face has no landmarks THEN the renderer SHALL draw the face box only (M1 behaviour).

**Independent Test**: face stage over fakes returns the expected people/faces/drop counts; the annotated canvas has
the colour at landmark pixels and the original image elsewhere.

---

### P1: Pinned models ⭐ MVP

**User Story**: As a user, I want the face models downloaded from their official sources and verified.

**Acceptance Criteria**:

1. **MDL-01** The YuNet adapter module SHALL declare `ModelAsset("yunet", <opencv_zoo URL pinned to commit
   f12e127>, "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4", "face_detection_yunet_2023mar.onnx",
   "MIT")`.
2. **MDL-02** The landmarker adapter module SHALL declare `ModelAsset("face-landmarker", <storage.googleapis.com
   …/face_landmarker/float16/1/face_landmarker.task>, "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
   "face_landmarker.task", "Apache-2.0")`.
3. **MDL-03** WHEN an adapter is built THEN it SHALL load from the model file path it is given (no lookup of its
   own); resolving `<models_dir>/<name>/<filename>` and the missing-file check belong to M2's `model_files` API, used
   by the composition root (RUN-04).
4. **MDL-04** WHEN the landmarker's module is imported (e.g. by the model catalogue or `vlts --help`) THEN
   `mediapipe` SHALL NOT be imported; it is imported only when a landmarker is built (import costs ~1.3 s and pulls
   matplotlib and sounddevice).

---

### P1: Faces in `vlts run` (last task, after M2 is on `main`)

**User Story**: As the user, I want `vlts run` to show faces and landmarks of the people it detects.

**Acceptance Criteria**:

1. **RUN-01** WHEN `vlts run` runs with person detection on and default options THEN each frame's analysis SHALL
   pass through the face stage (SCN-02) with YuNet and **no** landmarker.
2. **RUN-02** WHEN `--landmarks` is given THEN the face stage SHALL also fit landmarks with MediaPipe.
3. **RUN-03** WHEN `--no-faces` is given THEN no face model SHALL be loaded and the analysis SHALL be M2's.
4. **RUN-04** WHEN a needed face model file is missing THEN `vlts run` SHALL log a warning ending with
   `run: vlts models pull <name>` and skip that stage (YuNet missing → no face stage; landmarker missing with
   `--landmarks` → faces without landmarks) and run on; WHEN a model file is corrupt or mismatched (per M2's API)
   THEN it SHALL print `vlts: error: …` and exit 1 before opening the source.
5. **RUN-05** WHEN the face stage ran THEN the summary line SHALL end with `  faces dropped: K` (K = running total).

---

### P2: Contract suites (AD-010)

1. **TST-01** `FaceDetectorContract` SHALL run against `ScriptedFaceDetector`, YuNet over a scripted net (fast) and
   real YuNet (`heavy`): every face's box lies inside the frame; a uniform frame gives no face (real) / the script
   (fake).
2. **TST-02** `FaceLandmarkerContract` SHALL run against `FixedFaceLandmarker`, the MediaPipe adapter over a scripted
   fitter (fast) and real MediaPipe (`heavy`): a result is `None` or `FaceLandmarks`; a uniform frame gives `None`
   (real).
3. **TST-03** Heavy tests needing a model file SHALL skip with `run: vlts models pull <name>` when it is missing;
   tests needing a real face SHALL skip unless `VULTUS_FACE_IMAGE` is set.

---

## Edge Cases

- WHEN a YuNet box extends past the frame THEN it is clipped (FDT-03); keypoints may lie outside the frame (they
  stay finite).
- WHEN a face sits on the frame edge THEN the landmark crop is clipped, not padded (LMK-01), and the mapping uses the
  clipped origin and size (LMK-02).
- WHEN two people's boxes both contain a face centre THEN the head-anchor cost decides (ASC-02).
- WHEN the frame is smaller than 8 px THEN no landmark fit is attempted (LMK-05).
- WHEN landmark points fall outside the canvas THEN they are skipped, never wrapped by negative indexing (SCN-03).
- WHEN a person already carries a face upstream THEN the face stage replaces it (one source of truth per frame).

## Implicit-requirement dimensions

| Dimension | Resolution |
| --------- | ---------- |
| Input validation & bounds | FDT-03/04, LMK-05, SCN-01 |
| Failure / partial failure | FDT-04 (bad row skipped), LMK-03/04 (`None`), MDL-03 |
| Idempotency / retry | LMK-06 (`close` twice); YuNet holds no OS resource beyond the net |
| Auth / rate limits | N/A because local, offline inference |
| Concurrency / ordering | N/A because the runner is sequential (AD-007); SCN-02 keeps people order |
| Data lifecycle | NFR-04: crops live only in memory for one call, never written |
| Observability | RUN-05 dropped-face counter; latency measured at checkpoint 2 (NFR-09 per-stage timings are R1) |
| External-dependency failure | RUN-04 missing / corrupt model; MediaPipe stderr noise documented (cannot be silenced by env vars, spike) |
| State-transition integrity | FDT-06 input-size reset; LMK-06 closed state |

---

## Requirement Traceability

| ID | Story | Status |
| -- | ----- | ------ |
| FDT-01..06 | Detect faces | Pending |
| LMK-01..06 | Landmarks | Pending |
| ASC-01..05 | Association | Pending |
| SCN-01..04 | Scene + render | Pending |
| MDL-01..04 | Models | Pending |
| RUN-01..05 | `vlts run` | Pending (after M2) |
| TST-01..03 | Contracts | Pending |

**Coverage:** 35 requirements, all mapped to tasks (see `tasks.md`).

## Success Criteria

- [ ] `uv run poe check` green, coverage ≥ 87 %, `uv run poe heavy` green with the models present.
- [ ] Per-face latency measured (YuNet per frame at 720p, landmarks per face) and reported at checkpoint 2.
- [ ] On the owner's webcam, `vlts run --source webcam` shows the face box and landmarks on their face (manual).
