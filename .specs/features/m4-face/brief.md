# M4 — Milestone Master Brief (Face & landmarks) · lane C

You are the **milestone master for M4**. Project master: session `vultus-master` (`SendMessage`;
`ListAgents` if the name changed). The owner is asked only genuinely new, non-deducible questions.

## Read first (on demand, in this order)

1. `AGENTS.md` · 2. `.specs/PROJECT.md` (FR-06, NFR-01/03/04) · 3. `.specs/STATE.md` decisions (binding —
AD-005/006, AD-012) · 4. `.specs/features/m0-foundation/design.md` (`Face`, `FaceLandmarks`, `FaceDetector`,
`FaceLandmarker`, `FaceObservation`, `PersonObservation`) · 5. `.specs/features/m1-capture/design.md` ·
6. `.specs/LESSONS.md` (M1 candidates — apply them) · 7. this brief.

## Your job

tlc-spec-driven **Specify → Design → Tasks → Execute → Verifier** in worktree `../vultus-m4`
(branch `m4-face`). Sub-agents allowed. No user confirmation gates. Lane A (M2) runs in parallel on
`m2-person` and delivers `vlts models pull` + the person detector; keep `pyproject.toml`/`uv.lock`/`cli/*`
edits additive (I resolve conflicts).

**Checkpoints** (message `vultus-master`, wait for the reply):
1. After `spec.md` + `design.md` + `tasks.md` — ≤10-line summary + deviations + spike results. Don't execute
   before `approved`.
2. After the Verifier PASSes — verdict, commit range, gate/coverage/heavy, measured per-face latency.
   **Don't push or merge.** Commits: Conventional, **no AI trailer or mention**.

## Scope

- **`FaceDetector`**: YuNet via `cv2.FaceDetectorYN` (opencv_zoo ONNX, MIT), 5 keypoints → `Face`.
  Spike first: confirm the API exists in `opencv-python` 5.1 and works on CPU at 720p.
- **`FaceLandmarker`**: MediaPipe Face Landmarker, `mediapipe` 1.3.0 Tasks API (`face_landmarker.task`,
  Apache-2.0). Spike first: the 1.x API, and the strategy for the per-face port (`landmarks(frame, face)`) —
  crop around the YuNet box and map points back vs. one full-frame call cached per frame. Mind ≤3 faces at
  30 FPS (NFR-01). Its `opencv-contrib-python` pin is already neutralised on `main` (`[tool.uv]` override).
- **Runtimes**: YuNet runs on OpenCV DNN and MediaPipe on its own runtime — accepted exceptions to AD-005
  (named vendors in AD-006); no ORT here.
- **Models**: declare each file as a `vultus.shared.domain.ModelAsset` (pinned URL + SHA-256 + license) in your
  adapters. `vlts models pull` arrives with M2: until I tell you it is on `main`, heavy tests skip with the
  hint `vlts models pull <name>`.
- **Face ↔ person association**: pure, property-tested rule assigning each face to at most one person box
  (e.g. face centre inside + best overlap, one face per person); unmatched faces are dropped and counted.
- **Landmarks in the scene**: `FaceObservation` has no landmarks today. If FR-06 display needs them, propose an
  **additive** shared-kernel change (e.g. optional `points` ndarray, AD-012 ownership) at checkpoint 1 — don't
  import `face` types into `shared`.
- Rendering: draw face boxes (+ landmarks if added) through the existing renderer.
- **Wiring into `vlts run` is the last task** and needs M2's person boxes: do every other task first; I will
  tell you when to merge `main`.
- Tests: contract suites for `FaceDetector`/`FaceLandmarker` (fakes + real under `heavy`); no images of real
  people in the repo (synthetic frames → no faces; real faces only in heavy/manual webcam checks).

## Constraints

- Permissive only (AD-002); never commit weights, crops or frames (NFR-04). Tasks ≤ ~8; one commit per task;
  gate `uv run poe check`.
