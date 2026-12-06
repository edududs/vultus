# M3 — Tracking Specification

**Scope**: Large (new algorithm, first library door, CLI swap) · **Requirement**: FR-05 · **NFRs**: NFR-01, NFR-02, NFR-05, NFR-07

## Problem Statement

`vlts run` numbers people 1..n from the left on every frame (M2's provisional tracker), so an ID means "n-th
person from the left", colours swap when people cross, and the `Tracker` port's promise — an ID is never reused —
is broken on purpose. Later stages (M6 temporal smoothing of expressions, JSONL events) need an ID that follows a
person. M3 replaces the provisional tracker with an own ByteTrack (AD-006).

## Goals

- [ ] A person keeps one `track_id` while they stay in the scene, through crossings, brief occlusions and dropped
      frames; an ID is never given to anyone else (FR-05).
- [ ] Tracker update stays negligible inside the 33 ms frame budget: warm median < 1 ms for ≤ 20 detections
      (NFR-01).
- [ ] The provisional tracker is gone and `vlts run` tracks with ByteTrack.

## Out of Scope

| Feature | Reason |
| ------- | ------ |
| Re-identification by appearance (ReID embeddings, BoT-SORT/DeepSORT features) | FR-05 asks for ByteTrack: motion + IoU only; a person who leaves for longer than the lost buffer gets a new ID |
| Camera-motion compensation | Static webcam/screen scenes; ByteTrack has none |
| ByteTrack's `fuse_score` and duplicate-track removal (`remove_duplicate_stracks`) | Not needed for the acceptance scenarios; IoU-only cost as the brief states. Revisit if a real scene shows ID swaps |
| Drawing lost (unconfirmed this frame) tracks with a predicted box | Boxes drawn are this frame's evidence only |
| Track IDs / expressions in JSONL | M6 |
| Running detection every N frames with the tracker bridging the gap | AD-007 trick, only if profiling asks (R1) |

---

## Assumptions & Open Questions

| Assumption / decision | Chosen default | Rationale | Confirmed? |
| --------------------- | -------------- | --------- | ---------- |
| Thresholds | ByteTrack's published defaults: high `> 0.5`, low `> 0.1`, new track `≥ 0.6`, first-association match IoU `≥ 0.2` (`match_thresh` 0.8), low-score association IoU `≥ 0.5`, tentative association IoU `≥ 0.3`, confirm after 2 hits, lost buffer 30 frames at 30 FPS = **1.0 s** | Brief: published defaults unless measurement says otherwise | y (brief) |
| Boundary semantics | As ByteTrack's code: high is `score > 0.5`, low is `0.1 < score ≤ 0.5`, a new track needs `score ≥ 0.6`, a match needs `IoU ≥ min_iou`, a lost track is removed when `now − last_seen > 1.0 s` (exactly 1.0 s is kept) | Mirrors the reference; each boundary gets an exact-value test (L-009) | y |
| First step | On a tracker's first `update`, new tracks are confirmed at once (ByteTrack's `frame_id == 1` rule) | Without it, `--source image` (one frame) would show nobody — a regression from M2 | y |
| Which box/score a track reports | The box and score of the detection it matched **this step** | Always inside the frame and valid (the detector clips); no lag; the Kalman state is for association. ByteTrack reports the filtered box — deliberate deviation | y |
| ID numbering | IDs are given at **confirmation**, consecutively from 1 per tracker; tentative tracks have no public ID | Dense IDs on screen (ByteTrack's skip-on-tentative numbering looks random); still never reused | y |
| Time base | Kalman motion and the lost buffer use the frame `timestamp` (seconds), not frame counts; noise constants are ByteTrack's per-frame ones at a 30 FPS reference period | NFR-02 drops frames: a gap must widen the prediction, not be ignored | y |
| Decreasing timestamp | `update` refuses it with `InvalidValueError` (fail fast); equal timestamps are allowed | Port says non-decreasing; sources already guarantee it | y |
| Detector threshold on the tracked path | `vlts run` opens YOLOX with the tracker's low threshold (0.1); one source for the value | ByteTrack needs low-score boxes; the model's baked-in NMS keeps scores down to its own floor (measured at Design) | y |
| Performance test | Wall-clock, so it carries `@pytest.mark.heavy` (out of the fast gate) and prints the median | A timing assertion in the fast gate is flaky on a loaded machine | y |

**Open questions:** none — all resolved or logged above.

---

## User Stories

### P1: Stable IDs for the people on screen ⭐ MVP

**User Story**: As a viewer of `vlts run`, I want each person to keep one ID and colour while they stay in the scene
so that I (and M6) can follow them.

**Acceptance Criteria** (TRK = tracking behaviour, on synthetic detection sequences at 30 FPS unless stated):

1. **TRK-01** WHEN the same person is detected (score 0.9) on consecutive steps THEN the tracker SHALL return them
   on every step with the same `track_id`, the box and score of this step's detection.
2. **TRK-02** WHEN two people walk across each other at constant speed, their boxes overlapping for several
   steps, THEN each SHALL keep its own `track_id` after they separate.
3. **TRK-03** WHEN a confirmed person is not detected for up to 1.0 s and is then detected again near where their
   motion predicts THEN they SHALL get their old `track_id` back; while missing they SHALL NOT be returned.
4. **TRK-04** WHEN a confirmed person is not detected for more than 1.0 s THEN their track SHALL be removed, and a
   person detected there afterwards SHALL get a new `track_id` that no track ever had.
5. **TRK-05** WHEN one person's box jitters by a few pixels between steps THEN exactly one `track_id` SHALL ever
   be used for them.
6. **TRK-06** WHEN frames are dropped (timestamps jump by several frame periods) while a person moves at constant
   speed THEN the person SHALL keep their `track_id` (the prediction advances by elapsed time).
7. **TRK-07** WHEN a new person appears after the first step THEN they SHALL be returned only from their second
   consecutive matched step (confirmation), with the next unused `track_id`; a new detection seen once and then
   never again SHALL never be returned and SHALL NOT consume an ID.
8. **TRK-08** WHEN the tracker gets its first step THEN every detection scoring `≥ 0.6` SHALL be returned at once,
   with IDs 1..n.

**Independent Test**: scenario tests feed scripted `Detection` sequences to `ByteTracker.update` and assert the
returned IDs per step; no images, no model.

---

### P1: ByteTrack's two-stage association ⭐ MVP

**User Story**: As the tracker, I want to use low-score detections to keep existing tracks alive without letting
them create tracks so that partial occlusions do not break IDs and noise does not spawn people.

**Acceptance Criteria**:

1. **BYT-01** WHEN a confirmed person's detection score drops to the low band (`0.1 < s ≤ 0.5`) for some steps
   THEN they SHALL keep their `track_id` and be returned with the low score.
2. **BYT-02** WHEN low-band detections appear where no track is THEN no track SHALL be created and nothing SHALL be
   returned for them, on any step including the first.
3. **BYT-03** WHEN a detection scores `≤ 0.1` THEN the tracker SHALL ignore it entirely.
4. **BYT-04** WHEN an unmatched high detection scores `> 0.5` but `< 0.6` THEN no track SHALL be created for it;
   at exactly `0.6` one SHALL be.
5. **BYT-05** WHEN a high detection overlaps a track's predicted box with IoU exactly at the first-association
   minimum (0.2) THEN they SHALL match; just below it they SHALL NOT. Likewise 0.5 for the low-score stage and 0.3
   for tentative tracks.
6. **BYT-06** WHEN several detections compete for several tracks THEN the pairing SHALL be the one that matches
   the most pairs above the IoU minimum and, among those, has the least total `1 − IoU` (Hungarian).
7. **BYT-07** WHEN a tentative track misses one step THEN it SHALL be removed (it never gets an ID).
8. **BYT-08** WHEN a lost person is matched again within 1.0 s THEN it SHALL be in the first (high-score)
   association only — a low-score detection SHALL NOT revive a lost track.

**Independent Test**: unit + Hypothesis tests on the association, assignment and lifecycle with hand-built
detections.

---

### P1: Motion model (Kalman filter) ⭐ MVP

**User Story**: As the tracker, I want a constant-velocity Kalman filter over the box (centre, aspect ratio, height)
so that a moving person's next box is predicted for association.

**Acceptance Criteria**:

1. **KAL-01** WHEN a state the tracker can hold is predicted forward by `dt > 0` THEN its covariance SHALL grow:
   a strictly larger trace and no variance (diagonal entry) smaller; by `dt = 0` it SHALL be unchanged.
   _Amended at T3: `P_pred − P` is not positive semidefinite for a constant-velocity filter (the position/velocity
   cross term makes it indefinite), so the original PSD wording was a false property._
2. **KAL-02** WHEN a state is updated with a measurement THEN its covariance SHALL shrink (positive semidefinite
   difference, smaller trace) and stay symmetric.
3. **KAL-03** WHEN a static box is measured repeatedly THEN the state SHALL converge to it with velocity → 0.
4. **KAL-04** WHEN a box moves at constant velocity and is measured each step THEN the prediction error SHALL go to
   ~0 (the filter learns the velocity).
5. **KAL-05** WHEN predicting by `dt` THEN the mean SHALL advance by `velocity × dt / reference period` — at
   `dt = 1/30 s` exactly ByteTrack's one-frame step.
6. **KAL-06** WHEN a track is initiated from a box THEN the state's box SHALL equal that box exactly, with zero
   velocity.

---

### P1: `vlts run` tracks with ByteTrack ⭐ MVP

**User Story**: As a user, I want `vlts run` to box people with stable IDs and no low-score noise.

**Acceptance Criteria**:

1. **RUN-06** WHEN `vlts run` detects people THEN the person stage SHALL use the ByteTracker (the provisional
   tracker modules and their tests no longer exist).
2. **RUN-07** WHEN `vlts run` opens the person detector THEN its score threshold SHALL be the tracker's low
   threshold (0.1), from one place; the plain detector default stays 0.5.
3. **RUN-08** WHEN the detector returns a single low-score (`≤ 0.5`) person on an image or video THEN nothing SHALL
   be drawn for it; a `0.9` person SHALL be drawn with ID 1 on the first frame (image source included).
4. **RUN-09** WHEN the real YOLOX model runs at the low threshold on the synthetic golden frames THEN no person
   SHALL be drawn (heavy).

---

### P1: Contract and architecture

**Acceptance Criteria**:

1. **CON-01** One `Tracker` contract suite SHALL run against the tracker fake and the ByteTracker: an empty step
   returns nothing; a still person keeps one ID from the first step; two people far apart get distinct IDs; IDs in
   one step are distinct and `≥ 1`; never more tracks than detections; an ID that left is never given to a
   different person appearing elsewhere.
2. **ARC-05** `scipy` SHALL enter only through `vultus.tracking.domain.assignment`, listed in `LIBRARY_DOORS`; the
   guard's self-test SHALL prove the door opens for that module only and a domain module importing scipy anywhere
   else fails.
3. **ARC-06** `tracking/domain` SHALL import nothing but the stdlib, numpy, its own domain, `shared.domain` and
   the door.

---

### P2: Performance report

**Acceptance Criteria**:

1. **PERF-02** WHEN `ByteTracker.update` runs on 20 moving detections with 20 live tracks THEN its warm median SHALL
   be `< 1 ms` (heavy, printed for the checkpoint).

---

## Edge Cases

- WHEN `update` gets no detections THEN tracked people become lost (kept for 1.0 s) and nothing is returned.
- WHEN no frame arrives for longer than the buffer (a stall) THEN a person seen on the last frame SHALL keep their
  ID if matched: only tracks that missed a step (lost) expire. _Added after the Verifier's SPG-1._
- WHEN `lost_seconds = 0` THEN a person detected on every step SHALL keep their ID; one missed step forgets them.
- WHEN `update` gets a timestamp earlier than the previous one THEN it SHALL raise `InvalidValueError`; the same
  timestamp twice SHALL be accepted (prediction by 0).
- WHEN a lost track's prediction degenerates (non-positive height or aspect ratio after a long drift) THEN its IoU
  with every detection SHALL be 0 — no exception, no match.
- WHEN two detections are identical boxes THEN they SHALL go to distinct tracks (one each) or one stays unmatched;
  never one detection to two tracks.
- WHEN the config is built with inconsistent values (low ≥ high, new < high, an IoU outside `(0, 1]`,
  `confirm_hits < 1`, negative buffer) THEN `ByteTrackConfig` SHALL raise `InvalidValueError`.

---

## Implicit-requirement sweep

| Dimension | Coverage |
| --------- | -------- |
| Input validation & bounds | Config validation; decreasing timestamp refused; `Detection` already validates score/box |
| Failure / partial-failure states | Degenerate predicted boxes → IoU 0 (edge case) |
| Idempotency / retry / duplicates | Identical detections never double-assigned (edge case); IDs never reused (TRK-04, CON-01) |
| Auth boundaries & rate limits | N/A because local CLI, no callers |
| Concurrency / ordering | Timestamps non-decreasing (edge case); the runner is sequential (AD-007) |
| Data lifecycle / expiry | Lost buffer 1.0 s, tentative removed on a miss (TRK-04, BYT-07) |
| Observability | N/A because no new logging: the tracker is pure; the run summary is unchanged |
| External-dependency failure | N/A because scipy is a pure library (no I/O); model errors stay M2's (RUN-04/05) |
| State-transition integrity | tentative → confirmed → lost → removed, lost → confirmed on re-match; tentative never → lost (TRK-03/04/07, BYT-07/08) |

---

## Requirement Traceability

| Requirement ID | Story | Phase | Status |
| -------------- | ----- | ----- | ------ |
| KAL-01..06 | P1 Motion model | Execute | Implementing |
| BYT-06, ARC-05 | P1 Association (assignment door) | Execute | Implementing |
| BYT-01..05, BYT-07, BYT-08 | P1 Association | Execute | Implementing |
| TRK-01..08 | P1 Stable IDs | Execute | Implementing |
| CON-01 | P1 Contract | Execute | Implementing |
| RUN-06..09 | P1 `vlts run` | Execute | Implementing |
| ARC-06 | P1 Architecture | Execute | Implementing |
| PERF-02 | P2 Performance | Execute | Implementing |

**Coverage:** 35 total, 35 mapped to tasks, 0 unmapped.

## Success Criteria

- [ ] All TRK/BYT/KAL scenarios pass on synthetic sequences; contract suite green on fake + ByteTracker.
- [ ] `uv run poe check` exits 0; coverage ≥ 87 %; heavy suite green with the real models.
- [ ] PERF-02 median reported (< 1 ms).
