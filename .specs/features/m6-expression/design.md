# M6 — Design

**Spec**: `.specs/features/m6-expression/spec.md` · **Status**: Approved (checkpoint 1)

Binding decisions applied: AD-001 (vocabulary), AD-003 (layers; an adapter may import `learning.domain` —
M5 design §M6), AD-004 (frozen slotted VOs; stdlib `json` at the JSONL boundary), AD-005 (ORT, CUDA first,
sessions only from `shared.adapters.onnx_runtime`), AD-007 (missing → warn + skip; corrupt → exit 1), AD-010
(Hypothesis first, hand-written fakes, `heavy` for the real model), AD-012 (class order = `tuple(Expression)`;
arrays owned). Confirmed lessons: L-001 (drive the real adapter with the spec's worked example: a face at a
frame corner), L-002 (CLI decisions as pure functions + one end-to-end test), L-009 (exact boundaries:
`Δt = half_life` → weight ½; `Δt = 0`; SHA off by one digit).

## Architecture

```mermaid
graph LR
  CLI[cli/run.py<br/>composition root] -->|open_expression_classifier| ADP[face/adapters/expression.py<br/>OnnxExpressionClassifier]
  ADP -->|open_session| ORT[shared/adapters/onnx_runtime.py]
  ADP -->|from_json_dict, crop_box| CARD[learning/domain/model_card.py]
  ADP -->|pixel_square, replicate_crop| GEO[face/domain/geometry.py]
  CLI --> STAGE[runtime/application/faces.py<br/>FaceStage]
  STAGE --> READER[runtime/application/expressions.py<br/>ExpressionReader]
  READER -->|classify: 1 call/frame| PORT[(ExpressionClassifier port)]
  READER --> SMO[face/domain/smoothing.py<br/>ExpressionSmoother]
  SMO --> PRED[ExpressionPrediction.reading]
  CLI -->|--events| SINK[output/adapters/jsonl.py<br/>JsonlEventSink]
  SINK --> REC[output/domain/events.py<br/>event_record]
  RUNNER[SequentialPipelineRunner] -->|emit| SINK
```

Per frame: `PersonAnalysis` (YOLOX + ByteTrack) → `FaceStage.attach`: YuNet → `associate` → **one**
`classify` over the faces given to people → `ExpressionSmoother.update(timestamp, …)` → `FaceObservation(box,
reading, landmarks)` → runner emits to `JsonlEventSink` and shows on `LiveWindow`/`VideoFileSink` (the
annotator already draws `expression_label` when a reading exists — M1/M4 code, now pinned end to end).

## Code reuse

| Existing | Where | Use |
| -------- | ----- | --- |
| `ExpressionClassifier`, `EventSink` ports | `face/application/ports.py`, `output/application/ports.py` | implemented, unchanged |
| `ExpressionPrediction` | `face/domain/prediction.py` | + `reading()` (XPR-07) |
| `ExpressionModelCard.from_json_dict`, `FaceCropPolicy.crop_box` | `learning/domain/model_card.py` | card parsing + class-order refusal (EXP-04) and the float crop square — one source for the crop rule |
| `model_session` | `shared/adapters/onnx_runtime.py` | split: `open_session(path, *, name, hint, providers)` is extracted and reused; `model_session` keeps its behaviour |
| `sha256_of` | `shared/adapters/files.py` | card ↔ model integrity |
| `SequentialPipelineRunner(event_sinks=…)` | `runtime/application/sequential.py` | already emits each analysis; only wiring |
| `FrameAnnotator` + `expression_label` | `output/adapters/annotate.py`, `output/domain/annotation.py` | display already implemented |
| `ConstantExpressionClassifier`, `RecordingEventSink` | `tests/fakes.py` | fakes for contract suites |
| `write_shade_model` | `tests/learning/shade_model.py` | real ONNX on the fast gate (shade of the crop ⇒ class) |
| `FaceModels`, `install` | `tests/test_cli_run_faces.py`, `tests/onnx_models.py` | CLI tests with stand-in face models |

## Components

### 1. `ExpressionPrediction.reading()` — `face/domain/prediction.py`
`def reading(self) -> ExpressionReading: return ExpressionReading(self.top, self.confidence)`.

### 2. `ExpressionSmoother` — `face/domain/smoothing.py` (new, pure, numpy)
```python
EXPRESSION_HALF_LIFE = 0.5  # seconds

class ExpressionSmoother:
    def __init__(self, half_life: float = EXPRESSION_HALF_LIFE) -> None  # finite, >= 0 (SMO-07)
    def update(
        self, timestamp: float, predictions: Mapping[int, ExpressionPrediction], present: Collection[int]
    ) -> dict[int, ExpressionPrediction]
    @property
    def tracked(self) -> frozenset[int]   # ids with state (test/inspection)
```
`update`: drop state of ids ∉ `present` (SMO-05); `predictions.keys() ⊄ present` → `InvalidValueError`;
for each id: no state or `t < t0` → state = p (SMO-01/03); else `α = 1 if h == 0 else 1 − 2**(−(t−t0)/h)`,
`s ← s + α (p − s)` in float64, stored with `t0 = t` (SMO-02/03); returns float32 `ExpressionPrediction`s for
the ids in `predictions` only. State: `dict[int, tuple[float, NDArray[np.float64]]]`.

### 3. Crop geometry — `face/domain/geometry.py` (extend)
```python
@dataclass(frozen=True, slots=True)
class PixelSquare:  x: int; y: int; side: int   # side >= 1; x, y may be negative / past the frame

def pixel_square(box: BoundingBox) -> PixelSquare
    # side = max(1, round(max(w, h))); x = round(cx − side/2); y = round(cy − side/2)
def replicate_crop(image: NDArray[np.uint8], square: PixelSquare) -> NDArray[np.uint8]
    # image[np.ix_(clip(y..y+side), clip(x..x+side))]: side × side × C, nearest-pixel border
```
The adapter calls `pixel_square(card.crop.crop_box(face.box))`.

### 4. `open_session` — `shared/adapters/onnx_runtime.py` (refactor, additive)
```python
def open_session(path: Path, *, name: str, hint: str, providers: Sequence[str] = CUDA_FIRST) -> OnnxSession
def model_session(asset, models_dir, providers=CUDA_FIRST) -> OnnxSession:
    return open_session(require_model(asset, models_dir), name=asset.name, hint=pull_hint(asset.name), providers=providers)
```
`OnnxSession` protocol gains `get_outputs() -> Sequence[OnnxInput]` (name/shape; ORT's `NodeArg`).

### 5. `OnnxExpressionClassifier` — `face/adapters/expression.py` (new)
```python
TRAIN_HINT = "run: vlts train"
DEFAULT_EXPRESSION_MODEL = Path("expression/ferplus-cnn.onnx")   # under --models-dir
GREY, RESIZE, BORDER = "BT.601 luma from BGR (cv2.COLOR_BGR2GRAY)", "cv2.INTER_AREA", "replicate"

class OnnxExpressionClassifier:
    def __init__(self, session: OnnxSession, card: ExpressionModelCard) -> None
    def classify(self, frame: Frame, faces: Sequence[Face]) -> Sequence[ExpressionPrediction]

def read_model_card(model: Path) -> ExpressionModelCard         # <model>.json; CorruptModelError on any problem
def card_problems(card: ExpressionModelCard, model_sha256: str) -> list[str]   # pure: XPR-03 policy checks
def open_expression_classifier(model: Path, providers: Sequence[str] = CUDA_FIRST) -> OnnxExpressionClassifier
```
`open_expression_classifier`: model missing → `MissingModelError("expression model is not at P; run: vlts
train")` (XPR-04); card read + `card_problems` (SHA, aligned, border, grey, resize) → `CorruptModelError`
naming the card path and every problem; `open_session(model, name=card.name, hint=TRAIN_HINT)` (XPR-05/06);
input/output names checked against `session.get_inputs()/get_outputs()` (XPR-03).
`classify`: `[]` for no faces; else fill one `float32 [N, 1, s, s]` batch (crop → `cv2.cvtColor` →
`cv2.resize(INTER_AREA)` → `× value_max/255`), **one** `session.run([out], {in: batch})`, check shape
`(N, 7)`, wrap each row in `ExpressionPrediction` (XPR-01/02). Wrong shape → `CorruptModelError`.

### 6. `ExpressionReader` — `runtime/application/expressions.py` (new)
```python
class ExpressionReader:
    def __init__(self, classifier: ExpressionClassifier, smoother: ExpressionSmoother) -> None
    def read(self, frame: Frame, faces: Sequence[tuple[int, Face]], present: Collection[int]) -> dict[int, ExpressionReading]
```
One `classify(frame, [face …])` when `faces` is non-empty (none otherwise — but the smoother is always
updated so vanished tracks are dropped); prediction count ≠ face count → `VultusError` subclass
`ClassifierContractError` (runtime domain errors); returns `{track_id: smoothed.reading()}`.

### 7. `FaceStage` — `runtime/application/faces.py` (extend, additive)
`FaceStage(detector, landmarker, reader: ExpressionReader | None = None)`. `attach` computes the assigned
`(track_id, face)` pairs, calls `reader.read(frame, pairs, {p.track_id for p in people})` once, builds
`FaceObservation(face.box, readings.get(track_id), landmarks)`. Without a reader: unchanged (M4 tests hold).

### 8. Events — `output/domain/events.py` + `output/adapters/jsonl.py` (new)
```python
EVENTS_SCHEMA = "vultus.events/1"
def event_record(analysis: SceneAnalysis) -> dict[str, object]      # EVT-02 shape, rounding in one place

class EventsError(VultusError)   # output/domain/errors.py: "cannot write events to P: <reason>"
class JsonlEventSink:
    def __init__(self, path: Path) -> None        # open("w", encoding="utf-8", newline="\n", buffering=1); OSError → EventsError
    def emit(self, analysis: SceneAnalysis) -> None   # json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n"
    def close(self) -> None                        # idempotent
```
Line buffering = each line flushed at `\n` (EVT-04). Example line:
`{"schema":"vultus.events/1","frame_index":12,"timestamp":0.4,"people":[{"track_id":3,"box":[100.0,60.0,150.0,110.0],"face":{"box":[110.0,70.0,140.0,100.0],"expression":"happy","confidence":0.8712}}]}`

### 9. CLI — `cli/run.py` (additive)
New options: `--expressions/--no-expressions` (default on), `--expression-model PATH` (default
`<models-dir>/expression/ferplus-cnn.onnx`), `--events PATH`. Pure, injectable pieces (L-002):
- `expression_model_path(models_dir, explicit) -> Path`
- `expression_reader(*, expressions: bool, model: Path, providers=None) -> ExpressionReader | None` — the
  seam `open_expression_classifier` (lazy ORT import, WIR-06) is what tests replace; `MissingModelError` →
  one warning `expression reading is off: …` → `None` (WIR-03); `CorruptModelError` propagates (exit 1).
- `face_stage(..., reader: Callable[[], ExpressionReader | None] = lambda: None)` — called only once YuNet
  opened, so `--no-faces`/`--no-detect`/missing YuNet never open the expression model (WIR-05).
- `_check_options`: `--events` parent directory must exist (exit 2, EVT-05). Sink entered on the run's
  `ExitStack` (closed on every exit path, EVT-04), opened before the source.

### 10. README — "Usage" (USE-01/02) and "Event timeline (JSONL)" (EVT-07)

## Error handling

| Scenario | Handling | User sees |
| -------- | -------- | --------- |
| Model missing | `MissingModelError` → warning, reader `None` | `vlts: WARNING: expression reading is off: expression model is not at …; run: vlts train`, exit 0 |
| Card missing / bad JSON / schema / classes / SHA / policy / tensor names | `CorruptModelError` listing problems | `vlts: error: …`, exit 1, nothing opened after |
| ORT cannot load the file | `CorruptModelError` (via `open_session`) | exit 1 |
| CUDA unavailable | session on CPU + existing fallback warning | warning, continues |
| Model output shape ≠ `(N, 7)` / invalid scores | `CorruptModelError` / `InvalidValueError` | exit 1 |
| Classifier returns wrong count | `ClassifierContractError` | exit 1 |
| `--events` dir missing | `typer.BadParameter` | exit 2 |
| `--events` unwritable | `EventsError` | exit 1 |

## Risks & Concerns

| Concern | Location | Impact | Mitigation |
| ------- | -------- | ------ | ---------- |
| `OnnxSession` protocol lacks outputs | `shared/adapters/onnx_runtime.py:706` | can't check output name | add `get_outputs()` (ORT has it); fakes updated |
| `face_stage` already takes 5 keyword args | `cli/run.py:111` | growing wiring function | reader passed as one factory; decisions stay in pure helpers |
| SHA-256 of an 18.8 MB model each start | adapter | ~30 ms start-up | once per run; acceptable |
| Smoothing follows ids: an ID swap carries a reading to another face | tracker | brief mislabel | documented limit (spec edge cases) |
| Model is 18.8 MB / ~4.7 M params for 48×48 | M5 artefact | latency | measured at checkpoint (heavy test); FP16/R1 if over 5 ms |
| Coverage of a new ORT adapter | `face/adapters/expression.py` | blind spot | shade ONNX on CPU in the fast gate covers every line; real model under `heavy` |

## Tech decisions

| Decision | Choice | Rationale |
| -------- | ------ | --------- |
| Classifier home | `face/adapters/expression.py` (implements the face port), reads the card from `learning.domain` | port lives in `face`; card is learning's published contract (M5 design) |
| Smoother home | `face/domain/smoothing.py` | operates on `ExpressionPrediction`; pure; keyed by plain `int` ids, tracker-agnostic (WIR-07) |
| Orchestration | `runtime/application/expressions.py` | only runtime may combine face ports + domain per frame (AD-003) |
| JSONL record | pure `event_record` in `output/domain`; stdlib `json` in the adapter | AD-004: pydantic not needed for writing |
| Missing model with explicit path | warning, not usage error | one policy (AD-007) |

**STATE decision:** recorded by the project master as AD-012 convention (4): events schema
`vultus.events/1`; any change to a key or its meaning bumps the version.
