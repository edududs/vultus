# M4 — Face & Landmarks Design

**Spec**: `.specs/features/m4-face/spec.md` · **Brief**: `brief.md` (binding)
**Status**: Approved (project master, checkpoint 1, 2026-12-05)

Conforms to AD-001..AD-012. No AD is superseded. YuNet (OpenCV DNN) and MediaPipe (own runtime, LiteRT/XNNPACK)
are the exceptions AD-005 already names. One additive shared-kernel change is proposed (`FaceObservation.landmarks`)
(approved at checkpoint 1). Model-file lookup is M2's `shared/adapters/model_files.py`; M4 adapters take a path.

---

## Spike results (checkpoint-1 item)

Machine: the owner's laptop (16 logical CPUs), `opencv-python` 5.1.0.95, `mediapipe` 1.3.0, CPU only.

| Question | Result | Consequence |
| -------- | ------ | ----------- |
| `cv2.FaceDetectorYN` in `opencv-python` 5.1 | Present. `create(model, "", (w, h), score, nms, top_k)`, `setInputSize`, `detect(img) -> (int, N×15 float32 \| None)`; row = `x, y, w, h`, 5 × `(x, y)` keypoints (right eye, left eye, nose, right/left mouth corner), score. Uniform frame → `None` | Thin adapter; decode rows with numpy |
| YuNet latency, CPU, 720p group photo (median of 30) | 1280×720: **18.7 ms** (82 faces) · 960×540: 12.0 ms (73) · **640×360: 6.1 ms** (48, smallest found ≈ 17 px wide at 720p) | Detect on the frame downscaled to longer side 640 (FDT-02) |
| `mediapipe` 1.3.0 API | Same Tasks API as 0.10: `mediapipe.tasks.python.vision.FaceLandmarker.create_from_options(FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=…), running_mode=IMAGE, num_faces=k))`, `detect(mp.Image(SRGB, rgb)) -> FaceLandmarkerResult.face_landmarks: list[list[NormalizedLandmark(x, y, z, …)]]`, `close()` (idempotent). 478 points | Adapter over a narrow `LandmarkFitter` seam |
| Full frame vs crop per face | Full-frame 720p: **0/82** faces (group photo), **0/1** (62 px face), 0 at 120 and 200 px faces, **1/3** at 300 px faces — its internal short-range detector misses anything but a large, close face. Crop around the YuNet box: **4/4** fitted at 1.25×, 1.5×, 2.0× | **Crop strategy** (LMK-01); full-frame-cached rejected |
| Landmark latency per face | **≈ 10–11 ms** per call regardless of crop size (48 px … 256 px); 3 faces sequential ≈ 31–47 ms; `VIDEO` (tracking) mode no faster (11.3 ms) | ≤ 3 faces × 10 ms exceeds the 33 ms budget alone → landmarks only for faces matched to a person and **opt-in** (`--landmarks`, project master ruling); optimisation is R1 (AD-007) |
| GPU delegate | `BaseOptions(delegate=GPU)` → `NotImplementedError: GPU processing is disabled in build flags` (Windows wheel) | CPU only (Out of Scope) |
| ROI (`ImageProcessingOptions.region_of_interest`) | Not usable from the 1.3 Python API (no `RectF` container exposed) | Crop ourselves |
| Dependencies / licences | `mediapipe` 1.3.0 (Apache-2.0, `py3-none-win_amd64`) requires `absl-py`, `flatbuffers`, `sounddevice` (MIT), `matplotlib` (PSF-style, permissive) and `opencv-contrib-python` (dropped by the existing `[tool.uv]` override — verified: only `opencv-python` installed) | Permissive (AD-002, NFR-06) |
| Import cost | `import mediapipe.tasks.python.vision` ≈ **1.3 s** and imports `matplotlib` and `sounddevice` | Lazy import (MDL-04) |
| Typing | No `py.typed`, no stubs → 16 strict-pyright errors on a 10-line probe | Local stubs `typings/mediapipe/**.pyi` for the handful of names used (pyright's default `stubPath`) |
| stderr noise | ~20 C++ log lines (`absl`, LiteRT `INFO:`) on landmarker creation; `GLOG_minloglevel` / `TF_CPP_MIN_LOG_LEVEL` have no effect | Accepted, documented (cosmetic, like the doctor's OpenCV warning); not hidden by redirecting fd 2 (would also hide real errors) |
| Model files | YuNet `face_detection_yunet_2023mar.onnx` (232 589 B, MIT, opencv_zoo commit `f12e127`; identical bytes on the HF mirror) · `face_landmarker.task` float16 v1 (3 758 596 B, Apache-2.0) | `ModelAsset`s MDL-01/02 |

---

## Architecture Overview

```mermaid
graph LR
  subgraph shared
    SO[domain.scene: FaceObservation + landmarks]
    SC[domain.checks: finite_float32, point_count]
  end
  subgraph face
    FD[domain.association: associate, FaceAssignment]
    FG[domain.geometry: detection_size, landmark_crop, to_frame, centroid_inside]
    FY[adapters.yunet: YUNET, YuNetFaceDetector, decode_rows]
    FL[adapters.landmarks: FACE_LANDMARKER, CroppingFaceLandmarker]
    FM[adapters.mediapipe_fitter: MediaPipeFitter — lazy]
  end
  subgraph runtime
    RF[application.faces: FaceStage]
  end
  subgraph output
    OA[adapters.annotate: + landmark dots]
  end
  CLI[cli.run — last task] --> FY & FL & RF
  FL -. builds lazily .-> FM
  FY & FL --> FG & SM
  RF --> FD & SO
  RF -. ports .-> face
  OA --> SO
```

Per frame (after wiring): M2's analysis gives `people` → `FaceStage.attach(frame, people)`: `detector.detect(frame)`
once → `associate(person boxes, face boxes)` → for each assigned face `landmarker.landmarks(frame, face)` → new
`PersonObservation`s with `FaceObservation(face.box, None, landmarks)` → sinks render boxes + dots.

```
src/vultus/
├── shared/domain/{checks.py (+finite_float32, point_count), scene.py (+landmarks)}
├── face/domain/{association.py, geometry.py}          (arrays.py removed → shared.checks)
├── face/adapters/{yunet.py, landmarks.py, mediapipe_fitter.py}
├── runtime/application/faces.py                       FaceStage
├── output/adapters/annotate.py                        (+ landmark dots)
└── cli/run.py                                         (last task, after M2)
typings/mediapipe/**.pyi                               minimal stubs
tests/
├── face/{test_association.py, test_yunet.py (+ detection_size), test_landmarks.py (+ crop geometry),
│         test_face_detector_contract.py, test_face_landmarker_contract.py, real_models.py (heavy helpers)}
├── shared/test_scene.py (+)
├── runtime/test_face_stage.py
├── output/test_annotate.py (+)
└── test_cli_run.py (+, last task)
```

---

## Code Reuse Analysis

| Component | Location | How to use |
| --------- | -------- | ---------- |
| `Face`, `FaceLandmarks`, `FaceDetector`, `FaceLandmarker` | `face.domain`, `face.application.ports` | Implemented as-is; no port change |
| `BoundingBox.center`, `.clip`, `.width`, `.height` | `shared.domain.geometry` | Association eligibility, clipping YuNet boxes |
| `finite_float32` | `face/domain/arrays.py` | **Moved** to `shared.domain.checks` with a new `point_count` (shared by `Face`, `FaceLandmarks` and `FaceObservation`) — one copy |
| `ModelAsset.path_in` | `shared.domain.model_asset` | heavy tests resolve `models/<name>/<file>`; the CLI uses M2's `model_files` API (T8) |
| `FrameAnnotator`, `track_colour` | `output.adapters.annotate`, `output.domain` | Landmarks drawn in the person's colour on the reused canvas |
| `ScriptedFaceDetector`, `FixedFaceLandmarker` | `tests/fakes.py` | Contract-suite subjects and `FaceStage` fakes |
| Contract-class pattern | `tests/capture/test_frame_source_contract.py` | Same shape for `FaceDetectorContract`, `FaceLandmarkerContract` |
| Lazy heavy imports + subprocess `sys.modules` test | `cli/learning.py`, `tests/test_cli_learning.py:29` | MDL-04 |
| `poe heavy`, `heavy` marker | `poe_tasks.toml`, `pytest.toml` | Real-model tests |

### Integration points

| System | Integration |
| ------ | ----------- |
| `pyproject.toml` / `uv.lock` | `uv add "mediapipe>=1.3.0"` (runtime dep) — additive |
| `SceneAnalysis` | Unchanged; `FaceObservation` gains an optional third field with a default (existing positional calls keep working) |
| M2 analysis + catalogue | Last task: compose `FaceStage` after M2's person analysis; add `YUNET`, `FACE_LANDMARKER` to M2's model catalogue |
| `cli/run.py` | Last task: `--faces/--no-faces` (on), `--landmarks` (opt-in), summary suffix — additive |

---

## Components

### shared (T2)

- `checks.py` — `finite_float32(value) -> NDArray[np.float32] | None` (moved verbatim from `face/domain/arrays.py`);
  `point_count(value) -> int | None`: rows of a finite float32 `N × 2` array, else `None` (moved from `face.py`).
- `scene.py` — `FaceObservation(box, expression, landmarks: NDArray[np.float32] | None = field(default=None,
  compare=False))`; `__post_init__`: `landmarks` is `None` or `point_count(landmarks) ≥ 1`, else
  `InvalidValueError` (SCN-01). Docstring: owned (AD-012), excluded from `==`/hash (bulk data, not identity).

### face.domain (pure, Hypothesis-tested)

| Module | API | Spec |
| ------ | --- | ---- |
| `association.py` | `HEAD_ANCHOR = 0.1`; `FaceAssignment(frozen)`: `faces: tuple[int \| None, ...]` (per person → face index), `dropped: int`; `associate(people: Sequence[BoundingBox], faces: Sequence[BoundingBox]) -> FaceAssignment` — eligibility = face centre inside person box (inclusive); cost = `hypot(fx − pcx, fy − (p.y1 + HEAD_ANCHOR · p.height)) / p.width`; sort eligible `(cost, person, face)` ascending; greedy take | ASC-01..05 |
| `geometry.py` | `DETECTION_MAX_SIDE = 640`; `detection_size(width, height, max_side) -> tuple[int, int]` (FDT-02, `(W, H)` when already small); `CropRegion(frozen)`: `x1, y1, x2, y2: int` with `.width`, `.height`; `landmark_crop(box, frame_width, frame_height, *, scale=1.5, min_side=8) -> CropRegion \| None` (LMK-01, LMK-05; integer bounds `floor`/`ceil` then clipped); `to_frame(normalised: NDArray[np.float32], region) -> NDArray[np.float32]` (LMK-02); `centroid_inside(points, box) -> bool` (LMK-04) | FDT-02, LMK-01/02/04/05 |

`face/domain/arrays.py` is deleted (its function moved to `shared.checks`).

### face.adapters (fast-tested through seams; real models under `heavy`)

- `yunet.py`
  - `YUNET = ModelAsset("yunet", "https://media.githubusercontent.com/media/opencv/opencv_zoo/f12e12798e8314f7c074a6656816c048dcc95b7a/models/face_detection_yunet/face_detection_yunet_2023mar.onnx", "8f2383e4…52fa4", "face_detection_yunet_2023mar.onnx", "MIT")` (MDL-01).
  - `YuNetNet(Protocol)`: `setInputSize(size)`, `detect(image) -> tuple[int, MatLike | None]` — the slice of
    `cv2.FaceDetectorYN` used (typed against the cv2 stubs).
  - `decode_rows(rows: NDArray[np.float32], x_factor, y_factor, width, height) -> list[Face]` — FDT-03/04 (numpy).
  - `YuNetFaceDetector(net: YuNetNet, *, max_side=DETECTION_MAX_SIDE)` — `detect(frame)`: `detection_size` →
    `cv2.resize(INTER_AREA)` when smaller → `setInputSize` only when the size changes (FDT-06) → `net.detect` →
    narrow `None`/`MatLike` to `N × 15` float32 → `decode_rows`. `from_models(models_dir, *, score=0.9, nms=0.3,
    top_k=5000)` → `from_model(path, …)` = `cv2.FaceDetectorYN.create(str(path), …)` (heavy; MDL-03).
- `landmarks.py` (no mediapipe import at module level, MDL-04)
  - `FACE_LANDMARKER = ModelAsset("face-landmarker", "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task", "64184e22…bc9ff", "face_landmarker.task", "Apache-2.0")` (MDL-02).
  - `LandmarkFitter(Protocol)`: `fit(rgb: NDArray[np.uint8]) -> NDArray[np.float32] | None` (normalised `N × 2`),
    `close() -> None`.
  - `CroppingFaceLandmarker(fitter, *, crop_scale=1.5)` — `landmarks(frame, face)`: `landmark_crop` (`None` → `None`
    without fitting) → `cv2.cvtColor(crop, BGR2RGB)` (a new contiguous array; the frame is not touched) →
    `fitter.fit` → `to_frame` → `centroid_inside` → `FaceLandmarks` or `None`. `close()` once (LMK-06).
  - `mediapipe_landmarker(model_path: Path) -> CroppingFaceLandmarker` — imports
    `mediapipe_fitter` inside the function (`# noqa: PLC0415`).
- `mediapipe_fitter.py` — `MediaPipeFitter(model_path)`: `FaceLandmarker.create_from_options(IMAGE, num_faces=1)`;
  `fit` → `mp.Image(SRGB, rgb)` → `detect` → first face's `(x, y)` as float32 `N × 2`, or `None`; `close()`.
  Heavy-only (≈ 25 lines outside the fast gate's coverage; the project stays well above 87 %).
- `typings/mediapipe/…pyi` — `Image`, `ImageFormat.SRGB`, `tasks.python.BaseOptions`, `vision.FaceLandmarker`,
  `FaceLandmarkerOptions`, `FaceLandmarkerResult`, `RunningMode`, `NormalizedLandmark(x, y, z)`; nothing else.

### runtime.application (T6)

- `faces.py` — `FaceStage(detector: FaceDetector, landmarker: FaceLandmarker | None)`:
  `attach(frame, people: tuple[PersonObservation, ...]) -> tuple[PersonObservation, ...]` (SCN-02);
  `dropped_faces: int` (read-only property, running total). M6 extends it (it will need the `Face` per person for
  `ExpressionClassifier.classify`).

### output (T7)

- `annotate.py` — after a face box, if `face.landmarks is not None`: `xs, ys = rint(points).astype(intp)`; keep
  `0 ≤ x < W` and `0 ≤ y < H`; `canvas[ys, xs] = colour` (vectorised, no per-point `cv2.circle`; SCN-03/04).

### cli (T8, after M2 merges)

- `run.py` — options `--faces/--no-faces` (default on), `--landmarks` (default off); model paths resolved with
  M2's `model_files` API: missing → warning + stage skipped, corrupt → exit 1 before the source opens (RUN-04); the
  face adapters built inside the existing `ExitStack` (landmarker closed by it); `analyze = lambda frame: compose(m2_analysis(frame), stage)`; the
  summary gains `  faces dropped: K`. Option → behaviour decisions extracted into pure functions (L-002) and one
  end-to-end wiring test with fakes injected through the same factory seam the M2 wiring uses.
  Catalogue: `YUNET` and `FACE_LANDMARKER` appended to M2's list.

### Contract suites (TST-01..03)

```python
class FaceDetectorContract:
    @pytest.fixture
    def detector(self) -> FaceDetector: ...
    def frame(self) -> Frame: ...  # uniform synthetic frame by default
    def test_every_face_lies_inside_the_frame(self, detector): ...
    def test_a_uniform_frame_has_no_face(self, detector): ...  # skipped by scripted subjects


class FaceLandmarkerContract:
    def test_result_is_none_or_landmarks_inside_the_frame(self, landmarker): ...
    def test_a_uniform_frame_has_no_fit(self, landmarker): ...  # real adapter only
```

Subjects: scripted fake, YuNet over `ScriptedYuNetNet` (fast), real YuNet (`heavy`); `FixedFaceLandmarker`,
`CroppingFaceLandmarker` over `ScriptedFitter` (fast), real MediaPipe (`heavy`). `tests/face/test_real_models.py`
(`heavy`): skip with `run: vlts models pull <name>` when a file is missing; with `VULTUS_FACE_IMAGE` set, ≥ 1 face
whose 478 landmarks have their mean inside the face box. New fakes (`ScriptedYuNetNet`, `ScriptedFitter`) go in
`tests/fakes.py`.

---

## Error Handling Strategy

| Scenario | Handling | User impact |
| -------- | -------- | ----------- |
| Model file missing | M2's `model_files` API (T8) | warning `… run: vlts models pull yunet`; that stage skipped, run continues |
| Model file present but corrupt | `cv2.error` / MediaPipe `RuntimeError` propagates (traceback) | `pull` verifies SHA-256, so this means a hand-edited file; fail fast, no wrapping |
| Bad YuNet row (NaN, empty after clip) | Row skipped (FDT-04) | Face missing that frame |
| No fit / off-face fit / tiny crop | `None` (LMK-03..05) | Face box without dots |
| Face without a person | Dropped, counted (ASC-04) | `faces dropped: K` in the summary |
| MediaPipe stderr logs | Not suppressed (R1) | Cosmetic lines at start-up, only with `--landmarks` |

---

## Risks & Concerns

| Concern | Location | Impact | Mitigation |
| ------- | -------- | ------ | ---------- |
| Landmarks ≈ 10 ms/face CPU; 3 faces ≈ 30–47 ms | `mediapipe_fitter.py` | Below 30 FPS with 3 people (NFR-01) | Opt-in `--landmarks`; only matched faces; numbers reported; R1 (detect-every-N, threads) |
| YuNet 6 ms + M2 detector + landmarks on one thread | runtime | Frame budget | Downscale to 640 (spike); sequential runner (AD-007) |
| MediaPipe drags matplotlib/sounddevice and 1.3 s import | `pyproject.toml` | Slow CLI start, bigger install | Lazy import (MDL-04, subprocess test); accepted install size (permissive) |
| Untyped `mediapipe` | adapters | pyright strict noise | Minimal local stubs; only `mediapipe_fitter.py` touches them |
| Hand-written stubs drift from the library | `typings/mediapipe` | Wrong types → runtime error | Heavy test drives the real API through the same code; stubs cover only used names |
| `FaceObservation` field excluded from `==` | `shared/domain/scene.py` | Two scenes differing only in landmarks compare equal | Documented; equality of bulk arrays is ambiguous anyway (AD-004 `eq=False` precedent) |
| Overlap with M2 on catalogue / `cli/run.py` | cli | Merge conflicts | Model lookup is M2's (ruling); T8 after M2 merges; additive edits |
| No real face in the fast gate | tests | Real accuracy unseen | Opt-in `VULTUS_FACE_IMAGE` heavy test + manual webcam check |
| `face/domain/arrays.py` removal | imports | Other code importing it breaks | `grep` shows only `face.py`/`prediction.py` use it |

---

## Tech Decisions

| Decision | Choice | Rationale |
| -------- | ------ | --------- |
| Landmark strategy | Crop per face (1.5×), map back | Spike: full frame misses all but large faces |
| YuNet input | Longer side ≤ 640, rescale per axis | 3× faster, small faces still found |
| Association cost | Head-anchor distance / person width | Breaks the "inside two boxes" tie the overlap rule cannot |
| Fit sanity | Landmark centroid inside the face box | Guards against fitting a neighbour in the crop |
| Seams | `YuNetNet` and `LandmarkFitter` protocols inside the adapters, fakes in `tests/fakes.py` | Adapter logic fast-tested (L-001: drive the real call site); vendor calls heavy-only |
| Landmarks in the scene | Optional ndarray on `FaceObservation`, `compare=False` | FR-06 display; no `face` import in `shared` |
| Landmark drawing | Vectorised pixel set | 478 points × 3 faces per frame; no per-point draw calls |
| Model paths | Adapters take a path; lookup via M2's `model_files` | One owner (project master ruling) |

---

## Execution notes (T1–T7)

| Item | Note |
| ---- | ---- |
| M2 early cut merged (`b5adc9a`) | Heavy tests resolve files with M2's `require_model` (`tests/face/real_models.py`); `YUNET` and `FACE_LANDMARKER` appended to `cli/models.py` `CATALOGUE` (`cf510a5`, pulled forward from T8); M2's `models list` test now asserts each asset's own licence (YuNet is MIT) |
| Measured latency (720p, warm medians, real adapters) | YuNet **5.2–5.4 ms/frame**; landmarks **10.1–11.0 ms/face** (1–3 faces) |
| `ScriptedFitter`, `ScriptedYuNetNet`; `FixedFaceLandmarker.faces` | New fakes / one additive recording field in `tests/fakes.py` |
| Heavy suite | One `poe heavy` run hit the 60 s timeout once in a pre-existing hardware test; the rerun passed (62/62) |
