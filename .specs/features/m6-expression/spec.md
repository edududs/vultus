# M6 — Expression in the pipeline + JSONL timeline · Specification

**Milestone**: M6 (closes MVP v0.1.0) · **Requirements**: FR-08, FR-09 · NFR-01/02/03/04 · **Brief**: `brief.md`

## Problem Statement

M4 finds each tracked person's face and M5 trains and exports an expression CNN with a model card, but
`vlts run` never reads an expression: `FaceObservation.expression` is always `None` and nothing leaves the
run except pixels. M6 runs the trained model on every visible face, steadies the reading per person over
time, shows it, and writes a machine-readable timeline, which closes the MVP loop
(`models pull` → `dataset ferplus` → `train` → `run --events`).

## Goals

- [ ] `vlts run` shows, for each tracked person with a visible face, a smoothed expression label and its
      confidence, read by the trained ONNX model under the model card's preprocessing contract.
- [ ] `vlts run --events PATH` writes one versioned JSON line per analysed frame (no image data).
- [ ] Expression reading costs ≤ 5 ms median per frame for 3 faces on the RTX 4050 (CUDA EP), leaving
      NFR-01's 33 ms budget intact next to person detection (11.8 ms) and YuNet (5.3 ms). Spike
      (Specify): ORT session alone, real `ferplus-cnn.onnx`, 3 faces: CUDA 0.97 ms median (p95 1.35),
      CPU 6.71 ms.
- [ ] The README walks a new user end to end and states the limits honestly.

## Out of Scope

| Feature | Reason |
| ------- | ------ |
| Face alignment from landmarks before classifying | Card says `aligned: false`; the model was trained unaligned (R4 may revisit). |
| Expression model in the `models pull` catalogue | Trained locally; weights are never redistributed (AD-002). |
| Per-class scores, landmarks or crops in the JSONL | Timeline is a reading log, not a feature dump; crops are images (NFR-04). |
| A CLI option for the smoothing half-life | One tested default; tuning belongs to R4. Constructor parameter only. |
| Per-stage timings, FP16, threads | AD-007: measure first; R1. |
| Webcam data collection (`collect`) | R-series, not MVP. |

---

## Assumptions & Open Questions

| Assumption / decision | Chosen default | Rationale | Confirmed? |
| --------------------- | -------------- | --------- | ---------- |
| Default model path | `<models-dir>/expression/ferplus-cnn.onnx` (`--models-dir` / `VLTS_MODELS_DIR`); `--expression-model PATH` overrides | Equals the brief's `models/expression/ferplus-cnn.onnx` by default and lets `VLTS_MODELS_DIR` point a worktree at the main checkout's models, like every other model. | y (design) |
| A `--expression-model` that does not exist | Same as the default being missing: one warning `… run: vlts train`, stage skipped | One policy for one condition (AD-007); keeps `vlts run` usable without a trained model. | y (design) |
| Model present, card missing / unreadable / mismatched | Exit 1 (`CorruptModelError`) | The card is the preprocessing contract; running without it would read garbage (brief, AD-007). | y (brief) |
| Integrity of the model file | SHA-256 of the `.onnx` must equal the card's `model.sha256` | A card next to the wrong weights is a mismatch. Costs ~20 ms once at start. | y (design) |
| Pixel square of the crop | side `max(1, round(scale × max(w, h)))`, top-left `(round(cx − side/2), round(cy − side/2))` | Always square, deterministic; card fixes the float square (`FaceCropPolicy.crop_box`). | y (design) |
| Replicate border | Out-of-frame pixels take the nearest frame pixel (clamped indices = `cv2.BORDER_REPLICATE`), even when the square lies wholly outside | One rule with no special case; matches the card's `border: replicate`. | y (design) |
| Order of preprocessing | crop (BGR) → grey BT.601 (`cv2.COLOR_BGR2GRAY`) → `INTER_AREA` to `side × side` → float32 × `value_max / 255` | Card order; grey before resize is cheaper and equal up to rounding. | y (design) |
| Smoothing | Time-based EMA on the 7 scores: `α = 1 − 2^(−Δt / half_life)`, half-life **0.5 s**; `half_life = 0` = no smoothing | Robust to dropped frames (NFR-02): the weight depends on elapsed time, not frame count. | y (design) |
| Smoothing state lifetime | A track's state is dropped on the first frame its `track_id` is not among the scene's people; a person present without a visible face keeps it | Literal "dropped when the track disappears"; IDs are never reused, so memory stays bounded. | y (design) |
| JSONL granularity | One line per analysed frame, people nested; frames with nobody still produce a line | One `emit` = one line; the timeline keeps its gaps visible. | y (design) |
| Existing `--events` file | Overwritten (like `--record`) | Consistent with recording. | y (design) |
| `--expressions/--no-expressions` | Added, default on | Symmetric with `--faces/--no-faces`; lets the owner measure the stage's cost. | y (design) |

**Open questions:** none — all resolved or logged above.

---

## User Stories

### P1: Read each face's expression with the trained model ⭐ MVP

**User Story**: As a viewer, I want each visible face classified by the model I trained, preprocessed exactly
as it was trained, so that the reading means what the model card's metrics say it means.

**Acceptance Criteria** (XPR):

1. **XPR-01** WHEN `classify(frame, faces)` is called with N ≥ 1 faces THEN the adapter SHALL return N
   predictions in the order of `faces`, from exactly **one** ONNX Runtime call with input
   `float32 [N, 1, side, side]`; WHEN N = 0 THEN it SHALL return an empty sequence without calling ORT.
2. **XPR-02** WHEN a face is cropped THEN the crop SHALL be the pixel square defined in Assumptions (centre
   = face-box centre, side from `card.face_crop.scale` × longer side), with out-of-frame pixels replicated
   from the nearest frame pixel, converted to grey with BT.601 (`cv2.COLOR_BGR2GRAY`), resized with
   `INTER_AREA` to `card.input.side`, and scaled to `[0, value_max]`.
3. **XPR-03** WHEN the classifier is opened THEN it SHALL read the card at `<model>.json` with
   `ExpressionModelCard.from_json_dict` and refuse with `CorruptModelError` (message naming the path and the
   reason) a card that is missing, not JSON, fails the card schema (incl. a class list ≠ `tuple(Expression)`),
   names a model SHA-256 different from the file's, asks for `aligned: true` or a border other than
   `replicate`, names a grey conversion or resize other than the implemented ones, or names input/output
   tensors the ONNX graph does not have.
4. **XPR-04** WHEN the model file does not exist THEN opening SHALL raise `MissingModelError` whose message
   names the path and ends with the hint `run: vlts train`.
5. **XPR-05** WHEN the model file exists but ONNX Runtime cannot load it THEN opening SHALL raise
   `CorruptModelError` naming the path.
6. **XPR-06** The session SHALL be built by `vultus.shared.adapters.onnx_runtime` with CUDA first (AD-005),
   logging the existing one-line CPU-fallback warning when CUDA is not obtained.
7. **XPR-07** `ExpressionPrediction.reading()` SHALL return `ExpressionReading(top, confidence)` (the M0
   deferred mapping).

**Independent Test**: the shade-coded synthetic ONNX model (`tests/learning/shade_model.py`) classifies a
frame whose face squares are painted with known shades into those classes, in order, in one call.

---

### P1: Steady readings per person ⭐ MVP

**User Story**: As a viewer, I want each person's label to stop flickering between frames while still
following real changes, whatever the frame rate.

**Acceptance Criteria** (SMO):

1. **SMO-01** WHEN a track is observed for the first time (or after its state was dropped) THEN its smoothed
   scores SHALL equal that frame's prediction.
2. **SMO-02** WHEN a track with state `s` (last updated at `t0`) is observed with prediction `p` at `t > t0`
   THEN its scores SHALL become `s + α (p − s)` with `α = 1 − 2^(−(t − t0) / half_life)`; with
   `half_life = 0`, `α = 1`. At `t − t0 = half_life` the weight of `p` SHALL be exactly ½.
3. **SMO-03** WHEN `t = t0` THEN the state SHALL be unchanged (α = 0, half_life > 0); WHEN `t < t0` THEN
   the state SHALL restart from `p` (SMO-01).
4. **SMO-04** Smoothed scores SHALL always form a valid `ExpressionPrediction` (7 values in `[0, 1]` summing
   to 1 within 1e-3), for any sequence of valid predictions and timestamps.
5. **SMO-05** WHEN a frame's people do not include a `track_id` THEN that track's state SHALL be dropped;
   WHEN a person is present without a visible face THEN their state SHALL be kept unchanged and that frame
   SHALL carry no face and no reading for them (`face: null`): a stale label is never drawn nor emitted.
6. **SMO-06** Smoothing SHALL depend on elapsed time, not on frame count (NFR-02): from the same state, a
   constant prediction `p` observed at any number k ≥ 1 of increasing timestamps ending at `t0 + T` SHALL
   leave the same state (within 1e-6) as one observation of `p` at `t0 + T`, i.e. weight `1 − 2^(−T/half_life)`
   on `p`.
7. **SMO-07** A half-life that is negative, NaN or infinite SHALL be refused with `InvalidValueError`.

**Independent Test**: Hypothesis properties on the pure smoother with an explicit timestamp per update.

---

### P1: Expressions in `vlts run` and on screen ⭐ MVP

**User Story**: As a user, I want `vlts run` to read and show expressions by default, and to tell me, not
crash, when I have not trained a model yet.

**Acceptance Criteria** (WIR):

1. **WIR-01** WHEN faces are on and the model + card are valid THEN each frame SHALL classify the faces given
   to people in **one** `classify` call (faces no person got are not classified) and attach the smoothed
   `ExpressionReading` to each such person's `FaceObservation`.
2. **WIR-02** WHEN a reading is attached THEN the window and `--record` SHALL draw `"<expression> <NN>%"`
   (`expression_label`) above that person's face box in the track colour; the label is the argmax of the
   smoothed scores and the confidence is that class's smoothed score. WHEN a person has no visible face in a
   frame THEN nothing expression-related SHALL be drawn for them in that frame (SMO-05).
3. **WIR-03** WHEN the model is missing (default or `--expression-model` path) THEN `vlts run` SHALL log one
   warning `expression reading is off: … run: vlts train` and run with faces but no readings (exit 0).
4. **WIR-04** WHEN the model or card is corrupt/mismatched (XPR-03, XPR-05) THEN `vlts run` SHALL print
   `vlts: error: …` and exit 1 before opening the source.
5. **WIR-05** WHEN `--no-expressions`, `--no-faces`, `--no-detect` or no person model is in effect THEN the
   expression model SHALL not be opened and no reading is attached.
6. **WIR-06** `vlts --help` and `vlts run --help` SHALL NOT import `onnxruntime`, `scipy` or `mediapipe`.
7. **WIR-07** The expression stage SHALL work with any `Tracker` (fakes in tests, `ByteTracker` in
   `vlts run`): it keys state only by `PersonObservation.track_id`.

**Independent Test**: `vlts run --source image` with stand-in models and the shade ONNX + card: the window
fake receives an analysis whose person carries the expected reading.

---

### P1: JSONL event timeline ⭐ MVP

**User Story**: As an analyst, I want a timeline file of who showed which expression when, to analyse
after the run without any image leaving the machine.

**Acceptance Criteria** (EVT):

1. **EVT-01** WHEN `vlts run --events PATH` runs THEN `PATH` SHALL contain exactly one UTF-8 JSON object per
   analysed frame, `\n`-terminated, in frame order, including frames with no people.
2. **EVT-02** Each line SHALL have exactly the keys `schema` (`"vultus.events/1"`), `frame_index` (int),
   `timestamp` (seconds, float rounded to 1e-3), `people` (list, scene order); each person exactly
   `track_id` (int), `box` (`[x1, y1, x2, y2]` rounded to 1e-2), `face` (`null` or an object with exactly
   `box`, `expression` (`Expression` value or `null`), `confidence` (rounded to 1e-4, or `null` iff
   `expression` is `null`)).
3. **EVT-03** The file SHALL contain no image, crop, landmark or score array (NFR-04): every value is an
   int, float, string, null, or a list/object of those per EVT-02.
4. **EVT-04** Each line SHALL be on disk when `emit` returns (line-flushed), so an interrupted run keeps
   every frame written so far; `close` SHALL be idempotent, and `vlts run` SHALL close the sink on normal
   exit, error and Ctrl+C.
5. **EVT-05** WHEN `--events` names a file in a directory that does not exist THEN `vlts run` SHALL create
   that directory (with its parents); WHEN it cannot be created THEN `vlts run` SHALL fail with a usage error
   (exit 2) before opening anything; an existing file SHALL be overwritten. (Amended after the owner's first
   live run: a missing `runs/` folder must not block the documented command.)
6. **EVT-06** WHEN the file cannot be opened for writing THEN `vlts run` SHALL exit 1 with
   `vlts: error: cannot write events to PATH: …`.
7. **EVT-07** The schema SHALL be documented in the README with an example line and a pandas one-liner, and
   SHALL state that `expression`/`confidence` are the **smoothed** values (time-based EMA, half-life 0.5 s):
   `expression` = argmax of the smoothed scores, `confidence` = that class's smoothed score. Versioning
   follows AD-012 (4): any change to a key or its meaning bumps `vultus.events/1`.

**Independent Test**: the `EventSink` contract suite run on the fake and on `JsonlEventSink`; `vlts run
--source video --events out.jsonl --no-window` on the golden video yields one parseable line per frame.

---

### P2: End-to-end usage in the README (USE)

1. **USE-01** The README SHALL have a "Usage" section showing, in order, `vlts models pull`, `vlts dataset
   ferplus`, `vlts train`, `vlts run --events`, and the `--expression-model` / `--no-expressions` options.
   Every command and option shown SHALL be exactly the real CLI, verified by a fast test that runs
   `--help` for each command the README shows and checks each option it names is listed.
2. **USE-02** It SHALL state the limits: FER+ test accuracy and the per-class recall from the shipped card
   (weak classes named), 48 × 48 grey unaligned input, domain shift to webcams, landmarks CPU-only on
   Windows, expression ≠ feeling (AD-001).

---

## Edge Cases

- WHEN a face box is at a frame corner THEN the crop is still a full square (replicated border), never empty.
- WHEN a frame has more faces than people THEN only the faces assigned to people are classified.
- WHEN the classifier returns a prediction count ≠ face count THEN the stage SHALL raise `VultusError`
  (adapter contract broken), exit 1.
- WHEN the source is a single image THEN the reading is the raw prediction (SMO-01).
- WHEN two people swap track ids (tracker fault) THEN smoothing follows ids, not faces — documented limit.

---

## Requirement Traceability

| ID | Story | Phase | Status |
| -- | ----- | ----- | ------ |
| XPR-01..07 | P1 classifier | Execute | Verified |
| SMO-01..07 | P1 smoothing | Execute | Verified |
| WIR-01..07 | P1 wiring/display | Execute | Verified |
| EVT-01..07 | P1 JSONL | Execute | Verified |
| USE-01..02 | P2 README | Execute | Verified |

**Coverage:** 30 total, 30 mapped to tasks (T1–T8), 0 unmapped.

## Success Criteria

- [ ] `uv run poe check` green; coverage ≥ 87 %; `poe heavy` green with `VLTS_MODELS_DIR` → main checkout.
- [ ] Median expression latency for 3 faces ≤ 5 ms on CUDA (heavy test reports it; validation records it).
- [ ] A golden-video run with `--events` produces one valid line per frame.
