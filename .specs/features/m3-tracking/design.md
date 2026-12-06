# M3 — Tracking Design

**Spec**: `.specs/features/m3-tracking/spec.md` · **Status**: Draft (checkpoint 1)

Binding: AD-003 (guard, `LIBRARY_DOORS`), AD-004 (frozen slots value objects, arrays owned), AD-006 (own
ByteTrack), AD-007 (measure first, sequential runner), AD-010 (properties first, fakes, heavy marker). Confirmed
lessons applied: **L-001** (drive the real call site), **L-002** (CLI decisions as pure, injectable functions),
**L-009** (exact-boundary tests). Candidates kept in mind: L-010/L-012 (one place per setting, read it back).

---

## Approaches (Large → explored, recommendation first)

| | Approach | Verdict |
| - | -------- | ------- |
| **A** | **Own ByteTrack in `tracking/domain`**: vectorised numpy Kalman, IoU matrix, Hungarian through one scipy door, lifecycle in a small `ByteTracker` | **Chosen** — AD-006; pure, property-testable, ~300 lines, no vendor in the core |
| B | Wrap a library tracker (`supervision.ByteTrack`, MIT) in an adapter | Rejected — AD-006 says own; pulls a large dependency for 300 lines; frame-count buffer, not time-based (NFR-02) |
| C | Greedy IoU matching instead of Hungarian (no scipy) | Rejected — brief asks for Hungarian; greedy is not optimal on crossings (BYT-06) |

## Architecture Overview

```mermaid
graph TD
  subgraph cli [cli — composition root]
    PA[person_analysis]
  end
  subgraph tracking
    subgraph domain [tracking.domain — numpy + stdlib]
      CFG[ByteTrackConfig]
      BT[ByteTracker]
      KF[kalman: initiate / predict / update]
      IOU[boxes: iou_matrix, xyxy↔xyah]
      AS[assignment: match — the scipy door]
    end
    Y[adapters.yolox: open_person_detector score_threshold]
  end
  subgraph runtime
    PAN[application.analysis.PersonAnalysis]
  end
  PA -- "config.low_threshold" --> Y
  PA -- "ByteTracker(config)" --> PAN
  PAN -- "Tracker port" --> BT
  BT --> KF & IOU & AS
  AS -. "scipy.optimize.linear_sum_assignment" .-> SC[(scipy)]
```

Per frame, unchanged from M2: `PersonAnalysis(frame)` → `detector.detect(frame)` →
`tracker.update(detections, frame.timestamp)` → one `PersonObservation` per returned `Track` → `with_faces(...)`.
Only the tracker object (and the detector's threshold) changes in `cli/run.py`.

### One `update` step (ByteTrack, time-based)

```
0. refuse a non-finite timestamp or one < previous (InvalidValueError); elapsed = timestamp − previous (0 first)
1. expiry              : drop every LOST track unseen for more than lost_seconds (timestamp − last_seen > 1.0 s)
                         — before association, so it cannot be revived (TRK-04); a track seen on the last step
                         never expires here, whatever the frame gap (SPG-1 fix)
2. predict every live track (tentative, confirmed, lost) by `elapsed`
3. split detections: high = score > 0.5 · low = 0.1 < score ≤ 0.5 · rest ignored
4. first association   : (confirmed ∪ lost) × high, min IoU 0.2  → confirmed: update · lost: update + re-found
5. second association  : (confirmed not matched in 4) × low, min IoU 0.5 → update
                         confirmed still unmatched → LOST
6. tentative association: tentative × high left after 4, min IoU 0.3 → update, hits += 1,
                         confirm when hits ≥ confirm_hits (gets the next ID); unmatched tentative → removed
7. birth               : high left after 6 with score ≥ 0.6 → tentative (confirmed at once on the first step
                         or when confirm_hits == 1)
8. return              : confirmed tracks matched in 4–6 (and births confirmed in 7), each with THIS step's
                         detection box and score, ordered by track_id
```

_Amended at T4_: expiry moved before association (it was last), and ByteTrack's "zero the height velocity of lost
tracks before predicting" is not adopted — no AC needs it and the 1 s buffer bounds the drift; a collapsed
prediction simply overlaps nothing (`iou_matrix` → 0).

Lost tracks only re-match in stage 4 (high detections) — BYT-08, as ByteTrack (`r_tracked_stracks` excludes lost).

---

## Code Reuse Analysis

| Component | Location | How it is used |
| --------- | -------- | -------------- |
| `Detection`, `Track` | `tracking/domain/detection.py` | Input/output of `update`, unchanged |
| `Tracker` port | `tracking/application/ports.py` | Implemented structurally by `ByteTracker` (domain does not import application) |
| `BoundingBox.iou` | `shared/domain/geometry.py` | The single-pair reference: `iou_matrix` is property-tested equal to it (one meaning of IoU) |
| `InvalidValueError`, `is_unit_interval` | `shared/domain` | Config and timestamp validation |
| `PersonAnalysis` | `runtime/application/analysis.py` | Unchanged; receives the ByteTracker |
| `open_person_detector`, `YoloxPersonDetector(score_threshold=…)` | `tracking/adapters/yolox.py` | The constructor already takes the threshold; `open_person_detector` gains a pass-through and the detector a read-only `score_threshold` |
| `end2end_detector`, `install` | `tests/onnx_models.py` | Synthetic YOLOX graph for the RUN-07/08 CLI tests (no weights) |
| `LIBRARY_DOORS` + `test_a_library_door_opens_for_its_module_only` | `tests/test_architecture.py` | The self-test already names `vultus.tracking.domain.assignment`; M3 fills the real dict and asserts on it |
| `RecordingTracker`, `ScriptedPersonDetector` | `tests/fakes.py` | Kept; `RecordingTracker` delegates to the new fake |
| `model_file` / `MODELS_DIR` | `tests/face/real_models.py` | Heavy tests find models; extended to honour `VLTS_MODELS_DIR` (worktrees have no `models/`) |

### Integration points

| System | Integration |
| ------ | ----------- |
| `vlts run` person stage | `person_analysis` builds `ByteTrackConfig()` once, opens the detector with `config.low_threshold`, wraps `PersonAnalysis(detector, ByteTracker(config))` |
| Face stage (M4) | Untouched: it receives `PersonObservation`s whose boxes are detection boxes (inside the frame) |
| Output colours | `track_colour(track_id)` already keys on the ID — stable IDs give stable colours for free |

---

## Components

### `tracking/domain/boxes.py` — box arrays

- **Purpose**: vectorised geometry the tracker needs.
- **Interfaces**:
  - `boxes_array(boxes: Sequence[BoundingBox]) -> NDArray[float64]` — `(n, 4)` x1, y1, x2, y2 (`(0, 4)` when empty).
  - `iou_matrix(a: NDArray, b: NDArray) -> NDArray[float64]` — `(n, m)` IoU in `[0, 1]`; a degenerate row
    (non-positive width/height, non-finite) gives 0 against everything; never divides by zero.
  - `to_xyah(boxes) -> NDArray` / `to_xyxy(xyah) -> NDArray` — centre x, centre y, aspect `w/h`, height.
- **Tests**: Hypothesis — `iou_matrix[i, j] == a_i.iou(b_j)` for valid boxes (≈, 1e-9); symmetric; diagonal 1;
  degenerate → 0; `to_xyxy(to_xyah(b)) ≈ b`.

### `tracking/domain/kalman.py` — constant-velocity Kalman filter (KAL-01..06)

- **Purpose**: ByteTrack's (DeepSORT's) 8-state filter `[cx, cy, a, h, vcx, vcy, va, vh]` over `xyah`
  measurements, vectorised over `n` tracks, advanced by elapsed **seconds**.
- **Constants**: `REFERENCE_PERIOD = 1/30` s; `STD_WEIGHT_POSITION = 1/20`, `STD_WEIGHT_VELOCITY = 1/160`
  (ByteTrack's). Velocity unit = per reference period, so ByteTrack's noise model holds verbatim and
  `steps = elapsed / REFERENCE_PERIOD`:
  - transition `F(steps)`: position += velocity × steps;
  - process noise `Q(steps) = steps × diag(std_pos², std_vel²)` with ByteTrack's height-scaled stds
    (`[wp·h, wp·h, 1e-2, wp·h]`, `[wv·h, wv·h, 1e-5, wv·h]`) — variance grows linearly with time;
  - measurement noise `R = diag([wp·h, wp·h, 1e-1, wp·h]²)`;
  - initial covariance `diag([2wp·h, 2wp·h, 1e-2, 2wp·h, 10wv·h, 10wv·h, 1e-5, 10wv·h]²)`.
- **Interfaces** (pure, return new arrays; inputs are not modified):
  - `initiate(xyah: (n,4)) -> MotionState`
  - `predict(state: MotionState, elapsed: float) -> MotionState` (`elapsed ≥ 0`, else `InvalidValueError`)
  - `update(state: MotionState, xyah: (n,4)) -> MotionState` (gain via `np.linalg.solve` on the `(n,4,4)`
    innovation covariance; covariance re-symmetrised)
- **Data model**: `MotionState` — `@dataclass(frozen=True, slots=True)`: `mean (n, 8) float64`,
  `covariance (n, 8, 8) float64`; `__post_init__` checks shapes agree (AD-004; arrays owned, AD-012).
  `MotionState.take(indices)` / `MotionState.stack(states)` helpers for the tracker.
- **Tests**: Hypothesis properties KAL-01..04 (PSD difference via `eigvalsh ≥ −1e-9`, trace strictly
  monotone), KAL-05 exact one-frame step vs. a hand-computed ByteTrack step, KAL-06.

### `tracking/domain/assignment.py` — Hungarian, the scipy door (BYT-06, ARC-05)

- **Purpose**: the only module that imports scipy.
- **Interfaces**:
  - `Matching` — frozen slots: `pairs: tuple[tuple[int, int], ...]`, `unmatched_rows: tuple[int, ...]`,
    `unmatched_columns: tuple[int, ...]` (all sorted).
  - `match(iou: NDArray[float64], min_iou: float) -> Matching` — cost `1 − IoU`; pairs below `min_iou` are gated
    with a big-M cost `min(n, m) + 1` (larger than any sum of valid costs, so the solver first maximises the
    number of valid pairs, then minimises total cost), solved with `linear_sum_assignment`, gated pairs dropped.
    Empty dimensions → everything unmatched.
- **Tests**: Hypothesis against a brute-force optimum on ≤ 4×4 matrices (max #valid pairs, then min cost); every
  pair `≥ min_iou`; rows/columns used at most once; matched ∪ unmatched partitions both sides; exact boundary
  `iou == min_iou` matches, `nextafter` below does not (L-009).

### `tracking/domain/bytetrack.py` — `ByteTrackConfig`, `ByteTracker`

- **`ByteTrackConfig`** — `@dataclass(frozen=True, slots=True)`, ByteTrack defaults:
  `high_threshold=0.5`, `low_threshold=0.1`, `new_track_threshold=0.6`, `first_min_iou=0.2`,
  `second_min_iou=0.5`, `tentative_min_iou=0.3`, `confirm_hits=2`, `lost_seconds=1.0`.
  Validation: thresholds in `[0, 1]`, `low < high ≤ new_track`, IoUs in `(0, 1]`, `confirm_hits ≥ 1`,
  `lost_seconds ≥ 0` and finite → else `InvalidValueError`.
- **`ByteTracker(config: ByteTrackConfig = ByteTrackConfig())`** — implements `Tracker`:
  - `update(detections: Sequence[Detection], timestamp: float) -> tuple[Track, ...]` — the step above.
  - `config` (read-only property) — read back by the CLI test (RUN-07).
  - Internal `_Track` (`@dataclass(slots=True)`, mutable, private): `motion` row index / own `MotionState`,
    `phase: TrackPhase` (`TENTATIVE | CONFIRMED | LOST`, a private `Enum`), `hits`, `track_id | None`,
    `last_seen: float`. Per step the live tracks' states are stacked once, predicted once (vectorised), and
    written back — ByteTrack's `multi_predict`.
  - IDs: `_next_id` starts at 1, taken only at confirmation (spec decision).
- **Tests**: unit/Hypothesis per BYT AC and lifecycle transitions, config validation, timestamp refusal, degenerate
  predicted box.

### Acceptance scenarios and contract (tests only)

- `tests/tracking/scenarios.py` — small builders: `walk(start_box, velocity_px_per_s, timestamps)`,
  `jitter(box, amplitude, seed)`, `at_30_fps(n)` — synthetic detection sequences, no images.
- `tests/tracking/test_tracking_scenarios.py` — TRK-01..08 on `ByteTracker`.
- `tests/tracking/test_tracker_contract.py` — `TrackerContract` (CON-01), subclasses for the fake and
  `ByteTracker`.
- `tests/fakes.py` — `SequentialTracker` (reuses IDs every frame, cannot pass CON-01) is replaced by
  **`BoxKeyedTracker`**: the identical box keeps its ID, a new box gets the next one, never reused (≈10 lines).
  `RecordingTracker` delegates to it; `test_smoke` / `test_port_conformance` switch to it.

### `tracking/adapters/yolox.py` (+3 lines)

- `open_person_detector(models_dir, providers=CUDA_FIRST, *, asset=PERSON_DETECTOR, score_threshold=DEFAULT_SCORE_THRESHOLD)`
  passes the threshold through; `YoloxPersonDetector.score_threshold` read-only property.

### `cli/run.py` (person stage swap only)

```python
config = ByteTrackConfig()
detector = open_person_detector(
    models_dir, providers or CUDA_FIRST, asset=asset, score_threshold=config.low_threshold
)
return PersonAnalysis(detector, ByteTracker(config))
```

`PerFrameTracker` import goes; nothing else in `run()` changes (M4's `with_faces` wiring untouched).

### Deleted

`tracking/domain/provisional.py`, `tracking/adapters/provisional.py`, `tests/tracking/test_provisional.py`,
`provisional_tracks` from `tracking/domain/__init__.py`; `tests/runtime/test_person_analysis.py` moves to the fake.

### Dependencies

- Runtime: **`scipy`** (BSD-3-Clause, AD-002 ✓) — `uv add scipy`.
- Dev: **`scipy-stubs`** (BSD-3-Clause) — pyright strict needs types for `linear_sum_assignment`; no
  `# pyright: ignore` needed.
- `tests/test_architecture.py`: `LIBRARY_DOORS = {"vultus.tracking.domain.assignment": frozenset({"scipy"})}`;
  the self-test asserts on the real dict (no monkeypatch) and that `tracking.domain.bytetrack` importing scipy
  is a violation.

---

## Error Handling Strategy

| Error Scenario | Handling | User Impact |
| -------------- | -------- | ----------- |
| Timestamp goes backwards | `InvalidValueError` from `update` | `vlts: error: …`, exit 1 (a source bug, never expected) |
| Inconsistent `ByteTrackConfig` | `InvalidValueError` at construction | Developer error only (config is code, not CLI) |
| Degenerate predicted box of a long-lost track | IoU 0 → no match; removed at expiry | None |
| `predict` with negative elapsed | `InvalidValueError` (cannot happen via `update`, guarded at 0) | None |
| Missing / corrupt person model | Unchanged M2 behaviour (RUN-04/05) | Unchanged |

---

## Risks & Concerns

| Concern | Location | Impact | Mitigation |
| ------- | -------- | ------ | ---------- |
| The end2end graph has its own NMS score floor; if it were above 0.1 the low band would be partly empty | `tracking/adapters/models.py:14` | Fewer low-score boxes → ByteTrack's second stage weaker | **Closed**: measured floor 0.01 (see Measurements); the detector threshold stays one value from the config |
| `SequentialTracker` fake breaks the port it stands for | `tests/fakes.py:92` | Contract suite cannot run on it | Replaced by `BoxKeyedTracker` (T5) |
| Heavy tests read `Path("models")` relative to the CWD | `tests/tracking/test_yolox_heavy.py:21` | Fail in a worktree without `models/`; a junction to the main checkout would be deleted with the worktree | `real_models.MODELS_DIR` honours `VLTS_MODELS_DIR`; new heavy tests and `test_yolox_heavy` use `model_file` (T7) |
| Low threshold lets noise into the tracker | `cli/run.py` | Spurious boxes | Tracker never births below 0.6 and never returns tentative tracks (BYT-02/04, RUN-08/09) |
| Big-M gating differs from lapjv's `cost_limit` extension | `assignment.py` | Pairing can differ from reference ByteTrack in rare 3-way ties | Brute-force property pins our rule (max valid pairs, then min cost) — documented, deterministic |
| Python-level loop over tracks per step | `bytetrack.py` | Could exceed 1 ms at 20 tracks | Vectorised predict/update; PERF-02 measures; batch further only if it fails (AD-007) |
| IoU only, no ReID | — | A person leaving > 1 s returns with a new ID | Out of scope (spec); M6 smoothing is per ID |

---

## Tech Decisions (feature-local)

| Decision | Choice | Rationale |
| -------- | ------ | --------- |
| Where ByteTracker lives | `tracking/domain` (stateful but pure) | No I/O, no vendor; property-testable; the port is satisfied structurally |
| Reported box | this step's detection box + score | Valid and in-frame by construction; no lag; Kalman is for association |
| Time base | seconds → ByteTrack steps via `REFERENCE_PERIOD = 1/30` | ByteTrack's constants verbatim at 30 FPS; gaps widen uncertainty (NFR-02) |
| ID numbering | at confirmation, dense from 1 | Readable on screen; never reused |
| First step | births confirmed at once | `--source image` keeps working (RUN-08) |
| Gating | big-M + drop | scipy has no `cost_limit`; deterministic rule pinned by brute force |

### Proposed for STATE.md (project master decides)

- **AD-003 amendment**: first `LIBRARY_DOORS` entry — `vultus.tracking.domain.assignment` → `scipy` (BSD).
- **AD-006 note**: ByteTrack is time-based (seconds, 30 FPS reference) and reports the matched detection box.

---

## Measurements (Design)

- YOLOX end2end NMS (read from the graph's `NonMaxSuppression` inputs, pulled model): max 200 boxes/class,
  IoU 0.65, **score threshold 0.01**. The low band `(0.1, 0.5]` is fully available — the detector threshold of
  0.1 is the only cut. On random/noise inputs the graph returned max scores 0.012–0.046 (all below 0.1), plus a
  zero-score padding row the detector already drops. Risk row 1 is closed.
