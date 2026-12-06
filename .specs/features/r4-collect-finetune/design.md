# R4 — Design

**Spec**: `.specs/features/r4-collect-finetune/spec.md` · **Status**: Draft (checkpoint 1)

Binding decisions applied: AD-001 (expression vocabulary), AD-002 (no crop/take/weight committed), AD-003
(layers; adapters may import any context's domain; only `runtime.application` combines other contexts'
ports), AD-004 (frozen slotted VOs, stdlib `json` at boundaries), AD-005 (ORT for inference, torch only in
`learning/adapters/torch`), AD-007 (missing model → hint), AD-008 (own webcam set = R4 eval/fine-tune),
AD-010 (Hypothesis, hand-written fakes, `heavy`), AD-012 (owned arrays; class order; **card is the
preprocessing contract** → schema bump, proposed below). Confirmed lessons: L-001 (drive real adapters with
the worked example: face at a frame corner, eyes tilted 20°), L-002 (CLI decisions as pure functions + one
end-to-end test per command), L-009 (exact boundaries: `min_interval`, `min_change`, phase ends, tag-count
thresholds 2/3).

## Architecture

```mermaid
graph LR
  subgraph cli[cli — composition root]
    COL[vlts collect / list / study] ; CAL[vlts calibrate] ; CMP[vlts compare] ; TR[vlts train --collected]
  end
  subgraph rt[runtime.application]
    GC[GuidedCollection]
  end
  subgraph ld[learning.domain — numpy]
    TAG[ConditionTag / TakeMeta / FaceSidecar / stored_square]
    PLAN[CollectPlan / SparseSampler / thumbnail]
    SPL[split_takes / coverage]
    CALD[Calibration / fit_calibration]
    CARD[ExpressionModelCard v2]
  end
  subgraph la[learning.adapters]
    TW[TakeFolderWriter] ; TR2[read_takes / CollectedDataset]
  end
  subgraph fa[face]
    FD[face.domain: eye_angle / alignment_map]
    FP[face.adapters.crop: FacePixels]
    XC[OnnxExpressionClassifier]
  end
  subgraph oa[output.adapters.hardware]
    CW[CueWindow]
  end
  COL --> GC
  GC -->|FrameSource| WEBCAM[(capture: WebcamSource)]
  GC -->|FaceDetector| YUNET[(face: YuNet)]
  GC -->|TakeWriter port| TW
  GC -->|CueDisplay port| CW
  GC --> PLAN
  TW --> TAG
  TR2 -->|FaceCropper port, injected by cli| FP
  XC --> FP --> FD
  XC --> CALD
  CAL & CMP & TR --> TR2 & SPL & CALD
```

`vlts collect`: `WebcamSource` → per frame `YuNet.detect` → `GuidedCollection.step` (plan phase, largest face,
sampler) → `TakeWriter.add` (stored crop + sidecar) → `CueDisplay.show` → at the end `finish()`; any stop or
error → `discard()`.

Offline (`study`, `calibrate`, `compare`, `train --collected`): `read_takes(root)` → `split_takes(seed)` →
`CollectedDataset(takes, cropper=FacePixels(policy))` → 48×48 grey `LabelledSample`s + per-sample tags/face
size → existing `materialise` / `evaluate` / trainer.

## Code reuse

| Existing | Where | Use |
| -------- | ----- | --- |
| `WebcamSource`, `FrameSource` | `capture/adapters/hardware/webcam.py`, `capture/application/ports.py` | camera, unchanged |
| `YuNetFaceDetector`, `FaceDetector`, `Face` (box + 5 keypoints) | `face/adapters/yunet.py`, `face/domain/face.py` | detection; keypoints 0/1 = eyes |
| `pixel_square`, `replicate_crop`, `PixelSquare` | `face/domain/geometry.py` | stored crop and unaligned crop (one rule with M6) |
| `FaceCropPolicy`, `ModelInterface`, `ExpressionModelCard` | `learning/domain/model_card.py` | extended to v2 (calibration, alignment) |
| `OnnxExpressionClassifier`, `card_problems` | `face/adapters/expression.py` | crop moved into `FacePixels`; `aligned` refusal lifted; calibration applied |
| `LabelledSample`, `LabelledDataset`, `Subset`, `materialise`, `evaluate`, `ConfusionMatrix` | `learning/*` | collected dataset is one more `LabelledDataset` |
| `OnnxExpressionScorer`, `FileModelStore`, `train_model`, `TrainingJob`, `TorchExpressionTrainer` | `learning/*` | train/compare unchanged except a calibrated scorer wrapper |
| `signal_for_key`, `SinkSignal`, `fit_within`, `exclude_from_capture` | `output/domain`, `output/adapters/hardware` | cue window keys/size |
| `require_model`, `YUNET`, `ModelsDir`, `INTERRUPTED` | `shared/adapters/model_files.py`, `cli/options.py` | YuNet lookup, exit 130 |
| `sha256_of` | `shared/adapters/files.py` | variant card digest |

## Components

### 1. Collection domain — `learning/domain/collection.py` (pure)

```text
TAKE_SCHEMA = "vultus.collect-take/1"
STORED_SCALE = 2.5          # stored square = 2.5 × longer box side
STORED_MAX_SIDE = 256       # px; larger squares are area-downscaled

def normalise_tags(raw: Iterable[str]) -> tuple[str, ...]      # lower, dedupe, sorted; InvalidValueError naming a bad one
@dataclass(frozen=True, slots=True) class PlanSettings: start_delay=5.0; cue_seconds=3.0; capture_seconds=10.0   # finite, > 0 (delay ≥ 0)
@dataclass(frozen=True, slots=True) class SamplerSettings: min_interval=0.25; min_change=2.0                    # finite, ≥ 0
@dataclass(frozen=True, slots=True) class TakeMeta:            # TAK-02; to_json_dict / from_json_dict (field-naming errors)
    id; started; finished; tags; camera; resolution: tuple[int, int]; plan: PlanSettings; sampler: SamplerSettings
    counts: tuple[int, ...]  # per Expression; frames_seen; frames_with_several_faces; version
@dataclass(frozen=True, slots=True, eq=False) class FaceSidecar:  # TAK-01
    expression; seconds; frame_index; score
    frame_box: BoundingBox; square: PixelSquare-like (x, y, side ints, frame px); stored_side: int
    box: BoundingBox; keypoints: NDArray[float32] (5×2)   # in stored-crop pixels
    @property face_px -> float  # max(frame_box w, h)
def stored_geometry(box, keypoints, frame_index…) -> FaceSidecar   # square = round(2.5·max(w,h)) centred (same rounding as pixel_square); stored_side = min(side, 256); scale = stored_side/side
```
`learning.domain` cannot import `face.domain`, so the stored square uses its own `StoredSquare(x, y, side)`
built with the same rounding as `pixel_square` (pinned equal by a test).

### 2. Guidance domain — `learning/domain/guidance.py` (pure)

```text
class PhaseKind(StrEnum): GET_READY, CUE, CAPTURE, DONE
@dataclass(frozen=True, slots=True) class Phase: kind; expression: Expression | None; started: float; ends: float
class CollectPlan:                       # COL-02
    def __init__(self, settings: PlanSettings, order: tuple[Expression, ...] = tuple(Expression))
    def phase_at(self, elapsed: float) -> Phase        # half-open [start, end); elapsed ≥ total → DONE
    @property total -> float
def thumbnail(grey: NDArray[uint8], side: int = 16) -> NDArray[float32]   # block mean (np.add.reduceat), any size ≥ 1
class SparseSampler:                     # COL-04
    def __init__(self, settings: SamplerSettings)
    def offer(self, seconds: float, thumb: NDArray[float32]) -> bool       # keeps state of the last kept face
```

### 3. Ports

- `learning/application/ports.py`:
  - `TakeWriter`: `add(frame: Frame, face: Face-like box+keypoints+score, expression, seconds) -> None`,
    `finish(meta_without_counts…) -> TakeMeta`, `discard() -> None`, `@property kept -> tuple[int, ...]`.
    (`Face` is face.domain: learning.application may not import it → the port takes `BoundingBox`, keypoints
    array, score.)
  - `FaceCropper`: `__call__(image: NDArray[uint8], box: BoundingBox, keypoints: NDArray[float32]) -> NDArray[uint8]`
    (`side × side` grey).
- `output/application/ports.py`: `CueDisplay.show(frame: Frame, cue: Cue) -> SinkSignal`, `close()`;
  `Cue` (output.domain, frozen): phase label, expression text, seconds left, kept for this expression,
  face box or `None`, kept-this-frame flag.

### 4. `GuidedCollection` — `runtime/application/collection.py`

```text
class GuidedCollection:
    def __init__(self, *, source: FrameSource, detector: FaceDetector, writer: TakeWriter,
                 display: CueDisplay, plan: CollectPlan, sampler: SparseSampler) -> None
    def run(self) -> CollectOutcome      # COMPLETED | STOPPED | SOURCE_ENDED
```
Elapsed = `frame.timestamp − first.timestamp`. Per frame: phase; in CAPTURE: largest face (area, first on
tie) → unit-scale replicate crop → grey (numpy BT.601, same weights as cv2 within ±1) → `thumbnail` →
`sampler.offer(elapsed, thumb)` → `writer.add(…, seconds = elapsed − capture phase start)`; then
`display.show(frame, cue)`. Returns at DONE / STOP / `None` frame. The use case never deletes: the CLI calls
`writer.finish` or `writer.discard` from the outcome, inside `try/finally` (Ctrl-C and errors → `discard`).

### 5. Take store — `learning/adapters/takes.py`

```text
class TakeFolderWriter:                  # implements TakeWriter
    def __init__(self, root: Path, started: datetime, tags, camera: int) -> None   # reserves id: mkdir(exist_ok=False) in .staging, -2.. on collision with staged or final
    def add(...): square → face.domain.replicate_crop(frame.image, square) → cv2.resize(INTER_AREA) if side > 256
                  → cv2.imencode(".png") → bytes to <expr>/<NNNN>.png; sidecar JSON beside it
    def finish(...) -> TakeMeta: write take.json last, then (.staging/<id>).rename(<root>/<id>)
    def discard(): shutil.rmtree(staging, ignore_errors=False) — idempotent
def read_takes(root: Path) -> TakeListing   # complete takes (sorted by id), abandoned staging ids, broken take folders + reason
@dataclass class StoredTake: meta: TakeMeta; folder: Path; faces: tuple[FaceSidecar paths…]
class CollectedDataset:                  # LabelledDataset (+ tags_of(i), face_px_of(i), take_of(i))
    def __init__(self, takes: Sequence[StoredTake], cropper: FaceCropper)
```
PNG read: `np.fromfile` + `cv2.imdecode(IMREAD_COLOR)` (non-ASCII paths, as `ImageFolderDataset`). Files
listed once, sorted by (take id, expression order, NNNN).

### 6. Split and coverage — `learning/domain/takes.py` (pure)

```text
@dataclass(frozen=True, slots=True) class TakeKey: id: str; tags: tuple[str, ...]
@dataclass(frozen=True, slots=True) class TakeSplit: seed; test; validation; train   # tuples of ids, sorted
def take_rank(seed: int, take_id: str) -> str          # hashlib.sha256(f"{seed}:{id}").hexdigest()
def split_takes(takes: Iterable[TakeKey], seed: int) -> TakeSplit                 # TSP-01..05
def coverage(metas: Sequence[TakeMeta], split: TakeSplit) -> CoverageReport       # per tag: takes, faces per expression; missing list (LST-03)
```
`MIN_TAKES_TO_TRAIN = 8`, `MIN_FACES_PER_EXPRESSION = 20` (list hints only).

### 7. Crop & alignment — `face/domain/alignment.py` + `face/adapters/crop.py`

```text
def eye_angle(keypoints: NDArray[float32]) -> float        # radians of kp1 − kp0; 0 when level
def alignment_map(square: PixelSquare, centre: tuple[float, float], angle: float) -> NDArray[float64]
    # 2×3 inverse map dst(square pixels) → src(frame): src = R(angle)·(dst + square.xy − centre) + centre
class FacePixels:                                           # implements FaceCropper; CRP-01/02
    def __init__(self, crop: FaceCropPolicy, interface: ModelInterface) -> None
    def __call__(self, image, box, keypoints) -> NDArray[uint8]:
        square = pixel_square(crop.crop_box(box))
        pixels = replicate_crop(image, square) if not crop.aligned else cv2.warpAffine(
            image, alignment_map(square, box.center, eye_angle(keypoints)), (side, side),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        grey = cv2.cvtColor(pixels, COLOR_BGR2GRAY) if pixels.ndim == 3 else pixels
        return cv2.resize(grey, (s, s), interpolation=cv2.INTER_AREA)
```
`OnnxExpressionClassifier.classify` fills its batch with `FacePixels` (behaviour for unaligned cards
unchanged — M6 tests stay green); `card_problems` no longer refuses `aligned`.

### 8. Calibration & card v2 — `learning/domain/calibration.py`, `model_card.py`

```text
@dataclass(frozen=True, slots=True, eq=False) class Calibration:
    temperature: float; bias: NDArray[float32] (7,); fitted_on: str; samples: int
    def apply(self, scores: NDArray[float32]) -> NDArray[float32]     # CAL-01, row-wise, float64 inside
def fit_calibration(probabilities, labels, *, fitted_on: str) -> Calibration   # CAL-02
    # T: argmin NLL over np.geomspace(0.5, 4, 36); b: 2000 steps GD, lr 0.5, on class-balanced NLL + 1e-3‖b‖²,
    # absent classes masked to 0, b −= mean(b present)
```
Card: `CARD_SCHEMA = ".../2"`, reads `/1` and `/2`; `ExpressionModelCard.calibration: Calibration | None`;
`face_crop.alignment` = `"eye-line"` iff `aligned`. Classifier: `scores = card.calibration.apply(scores)` when
present. Scorer side: `CalibratedScorer(scorer, calibration)` (learning.application) for `compare`/`calibrate`.

### 9. CLI — `cli/collect.py` (new, registered in `app.py`) + `cli/learning.py` (extend)

```
vlts collect [--root data/collect] [--tag T]... [--camera 0] [--models-dir] [--start-delay 5]
             [--cue-seconds 3] [--capture-seconds 10] [--min-interval 0.25] [--min-change 2.0]
vlts collect list  [--root] [--split-seed 0]
vlts collect study --model M [--root] [--split-seed 0]
vlts calibrate --model IN --out OUT [--root] [--split-seed 0] [--crop-scale S] [--align/--no-align] [--fit/--no-fit] [--ferplus data/ferplus]
vlts compare --model M ... [--root] [--split-seed 0] [--ferplus data/ferplus]
vlts train ... [--collected ROOT] [--collected-share 0.2] [--crop-scale 1.25] [--align/--no-align] [--split-seed 0]
```
`collect` is a Typer group with `invoke_without_command=True` (the callback records when no sub-command).
Pure helpers (L-002): `parse_tags`, `collect_exit(outcome, kept) -> int`, `repeat_factor(share, n_fer, n_own)`,
`study_grid()`, `best_cell(rows)`, `compare_table(rows) -> str`. ORT/torch imported inside commands (`vlts
--help` probe stays green).

### 10. Cue window — `output/adapters/hardware/cue_window.py`

`CueWindow(title="Vultus collect")`: mirrored preview (display only; stored crops are not mirrored), big
expression name, phase + seconds left bar, faces kept, the face box (green flash on keep); `q`/Esc/close →
STOP via `signal_for_key`. Text placement math in `output/domain/cue.py` (pure, tested); drawing excluded
from coverage like the other hardware adapters.

## Data formats

`<root>/<id>/take.json`:
```json
{"schema": "vultus.collect-take/1", "id": "20261206-153012", "started": "2026-12-06T15:30:12-03:00",
 "finished": "2026-12-06T15:31:47-03:00", "tags": ["glasses", "lamp", "near"], "camera": 0,
 "resolution": [1280, 720], "plan": {"start_delay": 5.0, "cue_seconds": 3.0, "capture_seconds": 10.0,
 "order": ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]},
 "sampler": {"min_interval": 0.25, "min_change": 2.0}, "stored_crop": {"scale": 2.5, "max_side": 256},
 "counts": {"angry": 31, "...": 0}, "frames_seen": 2790, "frames_with_several_faces": 0, "version": "0.1.0"}
```
`<root>/<id>/happy/0007.json`:
```json
{"expression": "happy", "seconds": 49.32, "frame_index": 1480, "score": 0.93,
 "frame_box": [512.4, 201.0, 702.9, 438.6], "face_px": 237.6, "square": [311, 23, 594], "stored_side": 256,
 "box": [86.5, 76.6, 168.6, 179.0], "keypoints": [[110.2, 118.0], [146.9, 117.1], [128.4, 139.8],
 [114.0, 158.3], [143.2, 157.6]]}
```

## Error handling

| Scenario | Handling | User sees |
| -------- | -------- | --------- |
| Bad tag | `typer.BadParameter` before the camera opens | exit 2 naming the tag |
| YuNet missing | `MissingModelError` | exit 1 + pull hint, nothing written |
| Camera fails / stops | outcome SOURCE_ENDED or `SourceUnavailableError` → `discard` | `take discarded`, exit 1 |
| `q`/Esc/close | STOPPED → `discard` | `take discarded`, exit 0 |
| Ctrl-C | `KeyboardInterrupt` → `discard` in `finally` | `take discarded`, exit 130 |
| Disk error while writing | `OSError` → `discard` (best effort) → `DatasetError` | exit 1 naming the path |
| Zero faces kept | `discard` | `no face was kept; take discarded`, exit 1 |
| Broken take folder | reported by `list`; readers raise `DatasetError` only for files of a complete take | — |
| < 3 takes / empty train | `DatasetError("need at least 3 takes, have N")` | exit 1 |
| Card `/3` or bad calibration | `CorruptModelError` (classifier) / `InvalidValueError` | exit 1 |

## Risks & Concerns

| Concern | Location | Impact | Mitigation |
| ------- | -------- | ------ | ---------- |
| Owner's acted faces ≠ spontaneous ones | data | optimistic owner-test numbers | report says "acted, same person"; protocol asks for subtle→strong intensity and head motion |
| Few takes → noisy BA (a test take ≈ 200 faces) | split | small differences meaningless | `compare` prints per-split face counts; with 3 two-sided axes the coverage rule already holds out ≥ 2 test takes |
| Selection on validation with 1–2 takes | study | overfit grid choice | grid is small (10 cells); tie → v0.1.0 cell |
| `fear`/`disgust` hard to act | data | calibration may push bias wrong | class-balanced NLL with L2; per-class recall in the table exposes it |
| Double area resampling (stored downscale + model resize) | CRP-03 | ≤ 1 grey level drift | pinned by the CRP-03 property; documented |
| Hot-path cost of eye-line warp | `face/adapters/crop.py` | latency if alignment wins | warp only the square region (side ≈ 1.25×face); measured in the heavy test; ≤ 0.5 ms/face expected |
| Retrain needs ~10 min GPU per run | train | slow iteration | one fine-tune run planned (+1 if the share needs a change) |
| `vlts collect` window loop not in fast gate | `cue_window.py` | blind spot | use case driven with fakes; window drawing math pure; owner run is the live check |
| Card schema bump breaks v0.1.0 readers of new cards | AD-012 | an old binary refuses `/2` | intended (safe failure); `/1` still read by new code |
| `cli/learning.py` grows (249 lines) | CLI | god-module | new commands in `cli/collect.py` and `cli/compare.py`; learning only gains `--collected` wiring |

## Tech decisions

| Decision | Choice | Rationale |
| -------- | ------ | --------- |
| Fine-tune | Retrain on FER+ + owner takes, owner ≈ 20 % per epoch | No checkpoint exists; one seeded run, M5 recipe unchanged |
| Collection home | domain/adapters in `learning`, loop in `runtime.application` | Only runtime may combine capture + face + learning + output ports (AD-003) |
| One crop function | `FacePixels` in `face/adapters/crop.py`, injected into learning readers via `FaceCropper` | Run time, study, calibration and training cannot drift |
| Discard vs keep partial takes | Discard (staging folder + atomic rename) | Nothing half-written is ever read; a take is ~1.5 min |
| Split | Hash-ranked greedy coverage | Deterministic, seeded, order-free, low churn as takes are added |
| Study selection | On validation takes | Honest test numbers |

**STATE decisions to propose (project master records them):**
1. AD-012 amendment: model card schema `vultus.expression-model-card/2` (calibration + alignment); readers accept
   `/1`; any later key or meaning change bumps it.
2. AD-008 amendment: own-webcam data lives in takes (`vultus.collect-take/1`) under the main checkout's
   `data/collect`, split by take with the coverage rule; owner test takes are never used for training,
   calibration or model selection.
