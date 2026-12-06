# M2 — Person Detection & Models Pull Design

**Spec**: `spec.md` · **Brief**: `brief.md` (binding)
**Status**: Approved (project master, checkpoint 1, 2026-12-05) — as-built notes inline

Conforms to AD-001..AD-012 with three **proposed amendments** (project master decides, M2 does not edit
STATE.md): AD-003 guard (shared adapters), AD-005 (CUDA DLLs from NVIDIA wheels via `preload_dlls`), AD-006
(own YOLOX adapter instead of `rtmlib`). One additive contract change: `ModelAsset.archive_member`.

---

## Spike results (checkpoint-1 item)

Measured 2026-12-05 on the RTX 4050 Laptop (driver 621.40), `onnxruntime-gpu` 1.32.0, Python 3.13.

| Question | Result | Consequence |
| -------- | ------ | ----------- |
| `rtmlib` 0.0.16 vs own adapter | `rtmlib.RTMDet/YOLOX.__call__` return **boxes only, no scores** (`Detection.score` needs one); untyped (`Any`, no `py.typed`), `print()`s on every load, downloads zips to `~/.cache` **without SHA-256 checks**, pulls `tqdm`, and its preprocessing is 30 lines of `cv2.resize` + pad we would wrap anyway | **Own thin adapter** (letterbox + ORT session + rescale/clip/filter, ~120 lines, fully typed, pure parts property-tested). `rtmlib` is not added. AD-006 amendment proposed |
| Which ONNX | OpenMMLab `onnx_sdk` zips only (also on the HF mirror `Tau-J/RTMPose`, licence apache-2.0); each holds `end2end.onnx` (mmdeploy, **NMS baked in**): input `input 1×3×S×S float32`, outputs `dets 1×N×5` (x1,y1,x2,y2,score in input pixels) and `labels 1×N int64`; preprocessing from `pipeline.json`: keep-ratio resize, pad 114 to square, BGR, mean 0 / std 1 | `ModelAsset.archive_member`; NMS is part of the graph — the adapter does not repeat it |
| Latency at 1280×720, warm, CUDA EP, median of 50 (letterbox + run + post) | `yolox_tiny` (S = 416): **14.1 ms** (run 12.9) · `yolox_s` (640): 30.8 ms · `yolox_m` (640): 43.0 ms · CPU, `yolox_s`: 66–79 ms | Catalogue **`person-yolox-tiny`** only: leaves ~19 ms for face/landmarks/expression. No detect-every-N / FP16 needed now (R1) |
| Is `CUDAExecutionProvider` really active? | `get_available_providers()` lists CUDA even when it **cannot load** (`cublasLt64_13.dll` missing): the session silently falls back to CPU. After `onnxruntime.preload_dlls()`, `session.get_providers()` starts with CUDA | Always `preload_dlls()` before the first session; judge by `session.get_providers()`, never by `get_available_providers()`; doctor shows the real session |
| Where the CUDA 13 DLLs come from | Dev env today: from `torch/lib` (cu130, found by `preload_dlls`). Clean env **without torch** (`uv run --isolated --with "onnxruntime-gpu[cuda,cudnn]==1.32.0"`): `preload_dlls()` loads them from the NVIDIA wheels → CUDA active | Runtime dependency **`onnxruntime-gpu[cuda,cudnn]>=1.32`** (extras: `nvidia-cuda-runtime/nvrtc` 13, `cufft`, `curand`, `nvidia-cudnn-cu13` → `nvidia-cublas`). AD-005 amendment proposed |

SHA-256 of the pinned member `end2end.onnx` (tiny): `ceb11c07298f95c50d7c5abeb906d03340c85f23aa79e3e66966e7fb6c307250`.

---

## Architecture Overview

```mermaid
graph LR
  subgraph cli[cli — composition root]
    MOD[models.py: vlts models pull/list<br/>CATALOGUE] --- RUN[run.py: vlts run] --- DOC[doctor.py]
  end
  subgraph shared
    SD[domain: ModelAsset +archive_member,<br/>ModelCatalogue, AssetStatus, errors]
    SAP[application: ModelFiles port,<br/>pull_models use case]
    SA[adapters: files.sha256_of, download,<br/>HttpsModelFiles, onnx_runtime]
  end
  subgraph tracking
    TD[domain: Letterbox, detections_from,<br/>provisional_tracks]
    TA[adapters: PERSON_DETECTOR asset,<br/>YoloxPersonDetector, PerFrameTracker]
  end
  subgraph runtime
    RA[application: PersonAnalysis]
  end
  MOD --> SAP & SA & TA
  RUN --> TA & RA & SA
  DOC --> SA & TA
  TA --> SA & TD
  RA -. ports .-> tracking
  SAP --> SD
```

Per frame (RUN-03): `source.read()` → `PersonAnalysis(frame)` = `detector.detect(frame)` →
`tracker.update(detections, frame.timestamp)` → `SceneAnalysis(people=(PersonObservation(id, box, None)…))` →
sinks (the M1 annotator already draws boxes and `#id`). Still one sequential loop, no queue.

```
src/vultus/
├── shared/
│   ├── domain/{model_asset.py (+archive_member), models.py (ModelCatalogue, AssetStatus), errors.py (+4)}
│   ├── application/{ports.py (ModelFiles), models.py (pull_models, PullOutcome)}
│   └── adapters/{files.py (sha256_of, moved), download.py, model_files.py, onnx_runtime.py}
├── tracking/
│   ├── domain/{letterbox.py, postprocess.py, provisional.py}
│   └── adapters/{models.py (PERSON_DETECTOR), yolox.py, provisional.py}
├── runtime/application/analysis.py (+PersonAnalysis)
├── learning/adapters/{ferplus.py, model_store.py}   import sha256_of/download from shared (no copy)
└── cli/{models.py (new), run.py, doctor.py, app.py (+1 registration)}
tests/
├── onnx_models.py                  synthetic ONNX graphs built with `onnx.helper` (no weights committed)
├── shared/{test_model_catalogue.py, test_pull_models.py, test_model_files.py, test_onnx_runtime.py}
├── tracking/{test_letterbox.py, test_postprocess.py, test_provisional.py,
│             test_person_detector_contract.py, test_yolox_heavy.py}
├── runtime/test_person_analysis.py
└── test_cli_models.py · test_cli_run.py (+) · test_cli_doctor.py (+) · test_architecture.py (+shared adapters)
```

---

## Code Reuse Analysis

| Component | Location | How to use |
| --------- | -------- | ---------- |
| `ModelAsset`, `path_in` | `shared/domain/model_asset.py` | Contract as on `main` + optional `archive_member` |
| `sha256_of` | `learning/adapters/files.py` | **Moved** to `shared/adapters/files.py`; `ferplus.py`, `model_store.py`, `test_torch_trainer.py` import it from there (fact 2) |
| `ferplus.fetch` download loop (https check, `.part`, hash, rename) | `learning/adapters/ferplus.py:94` | **Extracted** to `shared/adapters/download.py:download_verified`; `fetch` keeps its signature/tests and maps `ModelDownloadError` → `DatasetError` prefixed with the relative path (its tests match `cannot download`, `non-https`, `sub/file.bin`) |
| `Opener` / `Readable` protocols | `ferplus.py:80` | Move with the downloader (same injection point for tests: a local opener, no network, no mocks) |
| `OnnxExpressionScorer` `_Session` Protocol slice | `learning/adapters/onnx_scorer.py` | Same typing technique in `shared/adapters/onnx_runtime.py`; the scorer keeps CPU for now (M6 may switch it to the helper) |
| `Detection`, `Track`, `PersonDetector`, `Tracker` | `tracking/domain`, `tracking/application/ports.py` | Implemented as-is |
| `BoundingBox.clip` | `shared/domain/geometry.py` | DET-02 clipping and empty-box drop |
| `SceneAnalysis`, `PersonObservation` | `shared/domain/scene.py` | Built by `PersonAnalysis` |
| `FrameAnnotator` (boxes, `#id`, colours) | `output/adapters/annotate.py` | Unchanged: already draws persons |
| `ScriptedPersonDetector`, `SequentialTracker` fakes | `tests/fakes.py` | First subjects of the `PersonDetector` contract; runtime tests |
| `golden_frame`, golden video writer | `tests/golden.py` | "no detections" on synthetic frames (heavy); CLI e2e video |
| `report()` in doctor | `cli/doctor.py` | New probes are plain `(label, callable)` pairs |

### Integration points

| System | Integration |
| ------ | ----------- |
| `pyproject.toml` / `uv.lock` | `onnxruntime-gpu[cuda,cudnn]>=1.32` moves to `[project] dependencies`, removed from `train` (additive for lane B: one line each) |
| `cli/app.py` | one line: `register_models(app)` (same pattern as `register_learning`) |
| `tests/test_architecture.py` | `adapter_violations` also permits `vultus.shared.adapters.*` (+ self-test) — proposed AD-003 amendment |
| M4 (lane C) | declares its `ModelAsset`s in `face/adapters`, appends them to `cli/models.py:CATALOGUE`, opens models with `require_model()` + `inference_session()` |

---

## Components

### shared.domain

- `ModelAsset.archive_member: str | None = None` — when set, `url` is a `.zip` and this POSIX member path inside
  it is the file stored at `path_in(models_dir)`; `sha256` always pins **the stored file**. Validation: relative,
  `/`-separated, no empty/`.`/`..` segments, no backslash, no drive colon.
- `models.py`:
  - `AssetStatus(StrEnum)`: `PRESENT`, `MISSING`, `CORRUPT`.
  - `ModelCatalogue(assets: Sequence[ModelAsset])` — frozen; duplicate names → `InvalidValueError` (MOD-10);
    `names -> tuple[str, ...]` (catalogue order); `select(names: Sequence[str]) -> tuple[ModelAsset, ...]` — empty →
    all; unknown → `UnknownModelError(unknown, known)`; duplicates in `names` collapse, order kept.
- `errors.py` (+): `UnknownModelError(VultusError)`, `ModelDownloadError(VultusError)`,
  `MissingModelError(VultusError)` (message: `model <name> is not at <path>; run: vlts models pull <name>`),
  `CorruptModelError(VultusError)` (hash mismatch, or an ONNX that cannot be loaded; message ends with the same hint). Helper `pull_hint(name) -> str` (in `model_asset.py`).

### shared.application

- `ports.py`: `ModelFiles(Protocol)` — `status(asset) -> AssetStatus` (no network); `fetch(asset) -> Path`
  (download, verify, atomically place; raises `ModelDownloadError`).
- `models.py`: `PullAction(StrEnum)` `PRESENT | DOWNLOADED | FAILED`; `PullOutcome(asset, action, path, error: str | None)`;
  `pull_models(assets, files, *, on_fetch: Callable[[ModelAsset], None] = ...) -> list[PullOutcome]` — per asset:
  `PRESENT` → skip; else `on_fetch(asset)`, `fetch`; `ModelDownloadError` → `FAILED` and continue (MOD-03, MOD-06).

### shared.adapters

- `files.py`: `sha256_of(path)` (moved verbatim).
- `download.py`: `Readable`, `Opener`, `https_opener(url)` (refuses non-https, `urlopen(timeout=60)`);
  `download_verified(url, sha256, target, *, opener=https_opener, member=None) -> None` —
  `tempfile.mkstemp(dir=target.parent, suffix=".part")` (unique, same volume → atomic `replace`); with `member`:
  archive to a second temp, `zipfile.ZipFile(...).open(member)` streamed into the part file (never `extractall`;
  `KeyError` → "archive has no <member>"); hash the part, mismatch → `ModelDownloadError(expected, actual)`;
  `os.replace(part, target)`; `finally` unlinks every temp (MOD-02, MOD-04). `OSError`/`URLError`/`BadZipFile` →
  `ModelDownloadError("cannot download <url>: …")`.
- `model_files.py`:
  - `HttpsModelFiles(models_dir: Path, opener: Opener = https_opener)` implements `ModelFiles`
    (`status` = is_file + `sha256_of` compare).
  - `require_model(asset, models_dir) -> Path` — the stored path, verified against its SHA-256; absent → `MissingModelError` (callers warn and skip the stage), other hash → `CorruptModelError` (callers exit 1) — project-wide policy (MOD-09). `status_of(asset, models_dir)` is shared with `HttpsModelFiles.status`.
- `onnx_runtime.py` (ORT stays inside adapters):
  - `CUDA_FIRST = ("CUDAExecutionProvider", "CPUExecutionProvider")`, `CPU_ONLY`.
  - `OnnxSession(Protocol)` slice: `run`, `get_inputs`, `get_providers`.
  - `model_session(asset, models_dir, providers=CUDA_FIRST) -> OnnxSession` (as built: `require_model` + load) — once per process
    `preload_dlls()` when CUDA is requested (`functools.cache`, exceptions → debug log); `SessionOptions.log_severity_level = 3`
    (no ORT spew, GPU-03); a load failure → `CorruptModelError(path)`; when CUDA was asked and
    `get_providers()[0] != "CUDAExecutionProvider"` → one `logging.warning("… running on the CPU")`.

### tracking.domain (pure, Hypothesis-tested)

- `letterbox.py`: `Letterbox(scale: float, width: int, height: int, side: int)` frozen/slots, `letterbox_for(frame_width,
  frame_height, side) -> Letterbox` with `scale = min(side/H, side/W)`, `width = min(side, round(W·scale))`,
  `height = min(side, round(H·scale))` — both ≥ 1 (DET-01).
- `postprocess.py`: `detections_from(rows: NDArray[float32] (N×5), labels: NDArray[int64] (N), letterbox,
  frame_width, frame_height, score_threshold) -> tuple[Detection, ...]` — finite rows only, label 0, score ≥
  threshold, coords `/ scale`, `BoundingBox` built only when `x1 < x2, y1 < y2`, then `.clip(W, H)`, `None` dropped,
  score clamped to `[0, 1]`, sorted by score desc (DET-02, DET-03, edge cases).
- `provisional.py`: `provisional_tracks(detections) -> tuple[Track, ...]` — IDs `1..n` by (centre x, centre y)
  (TRK-01). Docstring: provisional, breaks the port's "never reused" clause, deleted by M3.

### tracking.adapters

- `models.py`: `PERSON_DETECTOR = ModelAsset("person-yolox-tiny", <openmmlab zip url>, "ceb11c07…7250",
  "yolox_tiny_humanart.onnx", "Apache-2.0", archive_member="20230928/yolox_onnx/yolox_tiny_8xb8-300e_humanart-6f3252f9/end2end.onnx")`.
- `yolox.py`: `YoloxPersonDetector(model: Path, *, providers=CUDA_FIRST, score_threshold=0.5)` — opens the
  session via `inference_session`; input must be static `[1, 3, S, S]` else `CorruptModelError` (DET-06);
  `providers` property (doctor). `detect(frame)`: `letterbox_for` → reused `S×S×3 uint8` canvas filled with 114,
  `cv2.resize` into a reused `h×w×3` buffer (`dst=`), copied into `canvas[:h, :w]` (a strided view is not a valid
  `dst`) → reused `1×3×S×S float32` input via `np.copyto` of the transposed canvas → `run(["dets", "labels"])` → `detections_from` (DET-01..05). Buffers reallocated
  only when the letterbox changes. `open_person_detector(models_dir, …)` = `require_model(PERSON_DETECTOR, …)` + ctor.
- `provisional.py`: `PerFrameTracker` — `update(detections, timestamp) -> provisional_tracks(detections)`.

### runtime.application

- `analysis.py` (+): `PersonAnalysis(detector: PersonDetector, tracker: Tracker)` — `__call__(frame) -> SceneAnalysis`
  (RUN-03). `empty_analysis` stays (used with `--no-detect` / missing model).

### cli

- `models.py`: `CATALOGUE = ModelCatalogue((PERSON_DETECTOR,))` (M4 appends); `MODELS_DIR_OPTION`
  (`--models-dir`, `envvar="VLTS_MODELS_DIR"`, default `models`); `register(app)` adds `models pull` and `models list`.
  Pure, injectable cores (L-002): `pull_lines(catalogue, names, files, echo) -> int` (exit code) and
  `list_lines(catalogue, files, models_dir) -> list[str]`; the Typer commands only build `HttpsModelFiles`.
  Unknown name → `typer.BadParameter` (exit 2, MOD-05).
- `run.py` (+): options `--no-detect`, `--models-dir`. `person_analysis(*, detect, models_dir, asset, providers)` (as
  built) returns `empty_analysis` (disabled; or missing model after one `logging.warning`, RUN-04) or a
  `PersonAnalysis`; called inside the `try` before any source opens, so `CorruptModelError` → `vlts: error: …`,
  exit 1 (RUN-05). ORT is imported lazily inside it (`vlts --help` stays light, TRN-01). `cli/options.py` holds
  `INTERRUPTED` and `ModelsDir`.
- `doctor.py` (+): `onnx runtime` line unchanged (version + built-in providers); new `models` line (`name status` per catalogue
  entry, via `HttpsModelFiles.status`); new `inference` line: active providers of a real session on the person
  model, or `not checked: run: vlts models pull person-yolox-tiny` (GPU-04).

### Contract test class (AD-010)

```python
class PersonDetectorContract:
    @pytest.fixture
    def detector(self) -> PersonDetector: ...
    def test_boxes_lie_inside_the_frame_and_scores_in_unit_interval(...)  # golden frames, several sizes
    def test_scores_are_sorted_descending(...)
    def test_does_not_mutate_the_frame(...)                               # AD-012
```

Subjects: `ScriptedPersonDetector` (fake), `YoloxPersonDetector` on a **synthetic ONNX** (fast — graph returns
scripted `dets/labels` in input space, built in `tests/onnx_models.py`), `YoloxPersonDetector` on the pulled model
(`heavy`; plus "no detection on golden frames" and the PERF-01 benchmark).

---

## Error Handling Strategy

| Scenario | Handling | User impact |
| -------- | -------- | ----------- |
| Unknown model name | `UnknownModelError` → `typer.BadParameter` | usage error listing names, exit 2 |
| Network error / hash mismatch / missing archive member | `ModelDownloadError` per asset; temps removed | `NAME: failed: <reason>`; others continue; exit 1 |
| Ctrl+C during download | `finally` removes temps | `interrupted`, exit 130 |
| Model missing at `vlts run` | warning with pull hint | runs without boxes |
| Model missing when an adapter is built directly | `MissingModelError` | `vlts: error: … run: vlts models pull <name>`, exit 1 |
| Corrupt/unsupported model | `CorruptModelError` with hint | message, exit 1, resources closed |
| CUDA unavailable | CPU session + one warning | slower, works |
| Malformed model output row | row dropped | fewer boxes, no crash |

---

## Risks & Concerns

| Concern | Location | Impact | Mitigation |
| ------- | -------- | ------ | ---------- |
| Guard forbids `vultus.shared.adapters` from other contexts' adapters | `tests/test_architecture.py:80` | fact (2) cannot be applied as-is | amend `adapter_violations` to allow the shared kernel's adapters, with a self-test (AD-003 amendment, checkpoint 1) |
| NVIDIA wheels add ~1 GB to a runtime install; dev env then has two copies of the CUDA DLLs (torch's + NVIDIA's) | `pyproject.toml` | disk, first sync time | same CUDA major; `preload_dlls` prefers torch's when compatible — one set loaded per process. Accepted (AD-005) |
| OpenMMLab download host could move | `tracking/adapters/models.py` | pull fails | message names the URL; HF mirror `Tau-J/RTMPose` hosts the same zip (same member hash) — swap is one URL |
| HumanArt training data licence (weights are released under Apache-2.0 by OpenMMLab) | `PERSON_DETECTOR` | licence ambiguity for weights | weights are never redistributed (AD-002); licence shown by `models list`; flagged to the project master |
| ORT has no type stubs | `shared/adapters/onnx_runtime.py` | pyright strict noise | one `# pyright: ignore[reportMissingTypeStubs]` + `OnnxSession` Protocol slice (as M5's scorer) |
| `import onnxruntime` (~0.3 s) on every `vlts` command | `cli/run.py`, `cli/doctor.py` | slower `--help` | import the detector module lazily inside `run`/doctor probe (as `cli/learning.py` does) |
| Same-frame IDs are not stable across frames | `PerFrameTracker` | colours may swap when people cross | documented as provisional; M3 replaces the adapter in the composition root only |
| Detector latency 14 ms on a laptop GPU varies with power state | PERF-01 | flaky heavy test | budget assertion at 33 ms (2× margin); the measured median is reported, not asserted tightly |
| `ferplus.fetch` refactor touches merged M5 code | `learning/adapters/ferplus.py` | regression in dataset download | its 6 fetch tests stay unchanged and must pass |

---

## Tech Decisions

| Decision | Choice | Rationale |
| -------- | ------ | --------- |
| Detector integration | own `YoloxPersonDetector`, not `rtmlib` | spike: rtmlib drops scores, untyped, unverified downloads |
| Model | `yolox_tiny` HumanArt end2end ONNX (S = 416) | 14 ms at 720p; person-only; NMS in-graph |
| NMS | in the exported graph | mmdeploy end2end already applies it; repeating it is dead code |
| Archived assets | `archive_member`, `sha256` of the stored file | one hash meaning everywhere; `status` needs no archive |
| Temp files | `mkstemp` in the target dir | atomic same-volume rename, concurrent-pull safe |
| CUDA DLLs | `preload_dlls()` + NVIDIA wheels (`[cuda,cudnn]` extras) | only setup verified to activate CUDA without torch |
| Active provider | `session.get_providers()` | `get_available_providers()` lies when DLLs are missing |
| Shared download code | one `download_verified` used by `models pull` and `dataset ferplus` | same knowledge, one place (fact 2 extended) |
| Missing model at `run` | warn + run without detection | `vlts run` works on a fresh clone; `--no-detect` silences it |
| Models dir | `--models-dir` / `VLTS_MODELS_DIR`, default `models` | brief; env var for M4/M6 commands too |

**Proposed project-level changes (for the project master, not applied by M2):**

1. **AD-003** — the architecture guard lets any context's adapters import `vultus.shared.adapters` (shared
   infrastructure: download, hashing, ORT session); other cross-context adapter imports stay forbidden.
2. **AD-005** — CUDA 13/cuDNN 9 at runtime come from `onnxruntime-gpu[cuda,cudnn]` NVIDIA wheels, loaded by
   `onnxruntime.preload_dlls()` before the first session; GPU use is judged by `session.get_providers()`.
3. **AD-006** — person detection: OpenMMLab YOLOX (HumanArt, end2end ONNX) through an own thin adapter;
   `rtmlib` not used (pose in R3 decides again). The `override-dependencies` stay (mediapipe needs them).
4. **Contract** — `ModelAsset.archive_member` (optional, additive).
