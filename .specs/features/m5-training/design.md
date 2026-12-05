# M5 — Expression Training Design

**Spec**: `.specs/features/m5-training/spec.md` · **Brief**: `brief.md` (binding)
**Status**: Draft (checkpoint 1)

Conforms to AD-001..AD-012; none superseded. Verified facts (mirror alignment, CUDA 13) are in the spec.

---

## Architecture Overview

```mermaid
graph LR
  subgraph cli[cli — composition root]
    DS[vlts dataset ferplus] ; TR[vlts train] ; EV[vlts evaluate]
  end
  subgraph app[learning.application]
    MAT[materialise] ; TRAIN[train_model] ; EVAL[evaluate]
    P1([LabelledDataset]) ; P2([ExpressionTrainer]) ; P3([ExpressionScorer]) ; P4([ModelStore])
  end
  subgraph dom[learning.domain — numpy only]
    LBL[majority_label] ; ARR[LabelledArrays] ; SPL[stratified_holdout / class_weights]
    CM[ConfusionMatrix] ; CFG[TrainingConfig / TrainingSummary] ; CARD[ExpressionModelCard]
  end
  subgraph ad[learning.adapters]
    NPZ[NpzLabelledDataset] ; IMG[ImageFolderDataset cv2] ; FER[ferplus: download + prepare pyarrow/cv2]
    ORT[OnnxExpressionScorer] ; STORE[FileModelStore] ; TORCH[torch/: network, augment, TorchExpressionTrainer]
  end
  DS --> FER --> LBL
  TR --> TRAIN ; EV --> EVAL
  TRAIN --> MAT & P2 & P3 & P4 & CM & CARD
  EVAL --> P3 & CM
  NPZ & IMG -.implements.-> P1
  TORCH -.-> P2 ; ORT -.-> P3 ; STORE -.-> P4
```

Flow of `vlts train`: datasets → `materialise` (48×48 grey `LabelledArrays`) → `trainer.fit` (best-val
checkpoint) → `store.model_path(name)` → `trainer.export` → **parity check** (`trainer.predict` vs
`scorer.score` on ≤ 256 validation samples) → **test read for the first time** → `evaluate` → card → `store.save_card`.

---

## Code Reuse Analysis

| Component | Location | How to use |
| --------- | -------- | ---------- |
| `LabelledSample`, `LabelledDataset` | `learning/domain/sample.py`, `learning/application/ports.py` | unchanged; datasets yield samples, use cases consume the port |
| `Expression` order | `shared/domain/expression.py` | the class index everywhere (labels, outputs, matrix, card) — AD-012 |
| `ExpressionPrediction` invariants | `face/domain/prediction.py` | ONNX output must satisfy them (probabilities, sum 1 ± 1e-3) — EXP-01 |
| `InvalidValueError`, `as_array`, `is_unit_interval` | `shared/domain` | value-object validation style |
| `InMemoryLabelledDataset` | `tests/fakes.py` | first target of the dataset contract suite; new fakes added beside it |
| arch guard | `tests/test_architecture.py` | already forbids torch/cv2/pyarrow/onnxruntime outside adapters/cli — no change needed |

### Integration points

| System | Integration |
| ------ | ----------- |
| `cli/app.py` | **2 additive lines**: `from .learning import register` + `register(app)` (M1 also edits this file) |
| `pyproject.toml` / `uv.lock` | additive: `opencv-python` runtime dep (same as M1's), `train` extra, cu130 index + source, dev group self-reference |
| `.coveragerc` | additive omit `*/adapters/torch/*` |
| `poe_tasks.toml` | additive `heavy` task |
| M6 | reads `<name>.json` with `ExpressionModelCard.from_json_dict` (allowed: an adapter may import `learning.domain`) |

---

## Components

### Domain — `learning/domain/` (numpy + stdlib only)

| Module | Types / functions | Contract |
| ------ | ----------------- | -------- |
| `ferplus.py` | `FERPLUS_COLUMNS = ("neutral","happiness","surprise","sadness","anger","disgust","fear","contempt","unknown","NF")`; `DropReason(StrEnum)`: `NO_MAJORITY, CONTEMPT, UNKNOWN, NOT_A_FACE`; `majority_label(votes: Sequence[int]) -> Expression \| DropReason` | LBL-01. 10 non-negative ints in column order else `InvalidValueError`. Votes `≤ 1` → 0; `total = sum`; top value must be `> 0.5 × total` (so total 0 → `NO_MAJORITY`); winner = first index of the max (Microsoft `np.argmax`); contempt/unknown/NF → their reason |
| `arrays.py` | `MODEL_SIDE = 48`; `LabelledArrays` (`eq=False`): `images: NDArray[uint8]` `(N, 48, 48)`, `labels: NDArray[int64]` `(N,)` in `[0, 7)`; `.counts() -> NDArray[int64]` (7,) | owned arrays (AD-012); `N ≥ 0` allowed (empty is a value; use cases reject it) |
| `split.py` | `stratified_holdout(labels, fraction, seed) -> tuple[NDArray[intp], NDArray[intp]]`; `class_weights(counts, power) -> NDArray[float32]` | SPL-01: per class `k = min(round(n_c·f), n_c − 1)` (≥ 0), chosen with `np.random.default_rng(seed).permutation`; both outputs sorted. TRN-03: `w_c = (N/(K·n_c))^p` over present classes (`K` = number of present classes), absent → 0, then rescaled so the mean over present classes is 1 |
| `training.py` | `TrainingConfig` (epochs=60, batch_size=128, learning_rate=2e-3, weight_decay=0.05, label_smoothing=0.1, class_weight_power=0.5, seed=0); `EpochReport(epoch, train_loss, val_accuracy, seconds)`; `TrainingSummary(best_epoch, best_val_accuracy, epochs, device)` | validated: ints ≥ 1, lr > 0, wd ≥ 0, smoothing ∈ [0, 1), power ∈ [0, 1], seed ≥ 0 |
| `metrics.py` | `ConfusionMatrix` (`eq=False`, `counts: NDArray[int64]` 7×7); `ConfusionMatrix.of(true, predicted)`; `.total, .accuracy, .precision, .recall, .f1, .support` (arrays (7,)), `.balanced_accuracy, .macro_f1` | EVL-01/02; 0/0 → 0.0 via `np.divide(..., where=den > 0, out=zeros)`; macro over classes with support > 0 |
| `model_card.py` | `CARD_SCHEMA = "vultus.expression-model-card/1"`; `ModelInputSpec` (fixed values below); `FaceCropPolicy(scale=1.25, square=True, border="replicate", aligned=False)` + `.crop_box(box: BoundingBox) -> BoundingBox`; `CardMetrics(split, samples, accuracy, balanced_accuracy, precision, recall, support: tuple[...])`; `ExpressionModelCard(name, model_file, model_sha256, input, crop, classes, training: TrainingProvenance, test: CardMetrics)`; `.to_json_dict() -> dict[str, object]`, `ExpressionModelCard.from_json_dict(Mapping[str, object])` | EXP-03/04: `classes` must equal `tuple(e.value for e in Expression)`; unknown schema / missing or ill-typed field → `InvalidValueError` naming the field |

`ModelInputSpec` values (the contract M6 obeys):

```json
"input":  {"name": "faces", "layout": "NCHW", "shape": [null, 1, 48, 48], "dtype": "float32",
           "colour": "grey", "grey_conversion": "BT.601 luma from BGR (cv2.COLOR_BGR2GRAY)",
           "resize": "cv2.INTER_AREA", "value_range": [0, 255], "normalisation": "inside the model"},
"output": {"name": "scores", "shape": [null, 7], "kind": "probabilities (softmax inside the model)"},
"classes": ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"],
"face_crop": {"square": true, "scale": 1.25, "centre": "face box centre", "border": "replicate", "aligned": false}
```

`FaceCropPolicy.crop_box`: square of side `scale × max(w, h)` centred on the box centre (may exceed the
frame — the border policy says how to fill it). Gives M6 one tested function instead of prose.

### Application — `learning/application/`

| Module | Item | Contract |
| ------ | ---- | -------- |
| `ports.py` | `LabelledDataset` (kept) | — |
| | `ExpressionTrainer.fit(train: LabelledArrays, validation: LabelledArrays, config, on_epoch: Callable[[EpochReport], None]) -> TrainingSummary` | keeps the best-validation-accuracy weights (TRN-04) |
| | `ExpressionTrainer.predict(images: NDArray[uint8]) -> NDArray[float32]` | best weights; `(N,48,48)` → `(N,7)` probabilities |
| | `ExpressionTrainer.export(path: Path) -> None` | ONNX per EXP-01 |
| | `ExpressionScorer.score(images) -> NDArray[float32]` | same shapes as `predict` |
| | `ModelStore.model_path(name) -> Path`; `.digest(path) -> str` (SHA-256 hex); `.save_card(card) -> Path` | card next to the model |
| `datasets.py` | `materialise(dataset) -> LabelledArrays`; `Subset(dataset, indices)` (a `LabelledDataset` view) | every sample must be `48×48` grey else `InvalidValueError` naming the index |
| `evaluation.py` | `evaluate(scorer, data, batch_size=512) -> ConfusionMatrix` | EVL-04: empty → `EmptyDatasetError`; predicted = argmax (ties → first) |
| `training.py` | `train_model(*, trainer, scorer_for: Callable[[Path], ExpressionScorer], store, name, train, validation, test: LabelledDataset, config, provenance, on_epoch) -> ExpressionModelCard` | order: materialise train+val → fit → export → parity (EXP-02, `ExportMismatchError` with max Δ and #disagreements) → materialise **test** → evaluate → card → `save_card` |
| `errors.py` | `EmptyDatasetError`, `ExportMismatchError` (both `VultusError`) | — |

`test` is a `LabelledDataset` (not arrays) so "not read before training ends" is observable with a recording fake.

### Adapters — `learning/adapters/`

| Module | Item | Notes |
| ------ | ---- | ----- |
| `npz_dataset.py` | `NpzLabelledDataset(path)`; `save_split(path, arrays)` | arrays `images`, `labels`; `classes = tuple(Expression)` (DAT-05) |
| `image_folder.py` | `ImageFolderDataset(root, side=MODEL_SIDE)` | FLD-01..05; `cv2.imdecode(np.fromfile(...), IMREAD_GRAYSCALE)` (works with non-ASCII Windows paths) + `INTER_AREA` resize; error type `DatasetError(VultusError)` |
| `ferplus.py` | `PINNED: tuple[PinnedFile, ...]` (URL @ revision + SHA-256 below); `fetch(raw_root, opener=urlopen) -> None`; `prepare(raw_root, out_root) -> FerPlusManifest` | DAT-01..04: `.part` + hash + atomic `replace`; parquet via `pyarrow.parquet`, PNG via `cv2.imdecode(..., IMREAD_GRAYSCALE)`; labels via `majority_label`; sentinel = row count + agreement ≥ 0.5; writes `train/valid/test.npz` + `manifest.json` |
| `onnx_scorer.py` | `OnnxExpressionScorer(path, providers=("CPUExecutionProvider",))` | M5 scores on CPU (M2 owns the CUDA EP) |
| `model_store.py` | `FileModelStore(root=Path("models/expression"))` | writes `<name>.onnx` path / `<name>.json` (indent 2, sorted keys) |
| `torch/network.py` | `ExpressionNet` — 4 stages (64,128,256,512) × [conv3×3-BN-ReLU]×2, max-pool after stages 1–3 (48→6), GAP, dropout 0.4, linear 7 (~4.7 M params); `Deployable(net, mean, std)` = `x/255 → (x−mean)/std → net → softmax` | normalisation + softmax baked in (spec assumption) |
| `torch/augment.py` | `augment(batch, generator)` on-device: h-flip p .5, affine (rot ±15°, scale .9–1.1, shift ±8 %) via `affine_grid/grid_sample`, brightness/contrast ±0.2, random erasing p .25 | no torchvision dependency; seeded `torch.Generator` |
| `torch/trainer.py` | `TorchExpressionTrainer(device: "auto"\|"cuda"\|"cpu")` | data resident on device (25 k × 48² B ≈ 57 MB); AdamW + OneCycle; CE with `class_weights` + label smoothing; bf16 autocast on CUDA; seeding: `torch.manual_seed`, `use_deterministic_algorithms(True, warn_only=True)`, cuDNN deterministic / no benchmark; export: CPU fp32 copy, `torch.onnx.export` (opset ≥ 18, dynamic batch; exact exporter flags verified at T7 via docs) |

Pinned sources (verified 2026-12-05):

| File | URL | SHA-256 |
| ---- | --- | ------- |
| `fer2013-hf/train.parquet` | `https://huggingface.co/datasets/AutumnQiu/fer2013/resolve/9c0267afc93fa4d4bfc05d7ff1108a04f72e8392/data/train-00000-of-00001.parquet` | `f02d2f0013d424f087325ca802914b955f12d8a4bbb0d0b929defb2fecdf6f9b` |
| `fer2013-hf/valid.parquet` | `…/data/valid-00000-of-00001.parquet` | `3577f5721214e41710069bfeb55768f8e0abe877499f7652c1fa085dcd80f110` |
| `fer2013-hf/test.parquet` | `…/data/test-00000-of-00001.parquet` | `bed4a9621b660159a30305dace4042b7d602817939e2277d462c63de94f46c14` |
| `ferplus/fer2013new.csv` | `https://raw.githubusercontent.com/microsoft/FERPlus/ae2128abf776409c93e50cf7c9d87180673314e6/fer2013new.csv` | `9206e20d62f56475939f516847d61753e4860caeac9718b560129541b776fc2c` |

### CLI — `cli/learning.py` (composition only)

```
vlts dataset ferplus [--raw data/raw] [--out data/ferplus]
vlts train   [--source ferplus|folder] [--path P] [--val-path P | --val-fraction 0.1] [--test-path P]
             [--name ferplus-cnn] [--models models/expression] [--epochs 60] [--batch-size 128]
             [--seed 0] [--device auto|cuda|cpu]
vlts evaluate --model M.onnx [--source ferplus|folder] [--path P] [--split test]
```

`ferplus` defaults `--path data/ferplus`; `folder` requires `--path`. Torch, pyarrow and onnxruntime are
imported **inside** the command functions (`# noqa: PLC0415` with reason) so `--help`/`--version` stay light
(TRN-01); a missing extra → exit 1 with the `uv sync --extra train` hint. Output formatting (tables) lives here.

### Build

```toml
[project.optional-dependencies]
train = ["torch>=2.14.1", "onnx", "onnxscript", "onnxruntime-gpu>=1.32", "pyarrow"]
[tool.uv.sources]
torch = [{ index = "pytorch-cu130", marker = "sys_platform == 'win32' or sys_platform == 'linux'" }]
[[tool.uv.index]]
name = "pytorch-cu130"
url = "https://download.pytorch.org/whl/cu130"
explicit = true
[dependency-groups]
dev = [..., "vultus[train]"]   # verified: uv 0.11.19 resolves a self-referencing extra in a group
```

`onnxruntime-gpu` (not `onnxruntime`) so M2's runtime ORT does not clash with a CPU wheel (both own the
`onnxruntime` module); M2 promotes it to a runtime dependency. `opencv-python` is a runtime dependency
(dataset decoding; identical to M1's line).

---

## Error Handling Strategy

| Scenario | Handling | User impact |
| -------- | -------- | ----------- |
| Hash mismatch / HTTP error | delete `.part`, raise `DatasetError(url, expected, got)` | CLI exit 1 with the file and URL |
| Mirror misaligned | `DatasetError("split X: agreement 0.19 < 0.5")` | CLI exit 1, nothing written |
| Bad folder name / empty / undecodable file | `DatasetError` naming the path | exit 1 |
| Sample not 48×48 grey in `materialise` | `InvalidValueError(index)` | exit 1 (programming error in an adapter) |
| ONNX ≠ torch | `ExportMismatchError(max Δ, disagreements)`; model file kept for inspection, no card | exit 1 |
| torch missing / CUDA requested but absent | friendly message; `auto` falls back to CPU with a warning line | exit 1 / continues |
| Card with wrong schema/classes | `InvalidValueError` | M6 refuses to load |

---

## Risks & Concerns

| Concern | Location | Impact | Mitigation |
| ------- | -------- | ------ | ---------- |
| Torch adapter not exercised by the fast gate | `learning/adapters/torch/*` | coverage blind spot | heavy CPU tests (determinism, parity, card); `.coveragerc` omit documented (flagged at checkpoint) |
| Dev env now downloads torch (~2.5 GB) on `uv sync` | `pyproject.toml` dev group | slow first sync for every lane | needed for pyright strict over the adapter; documented in README |
| ORT-gpu + torch cu130 DLLs in one process (Windows) | export/parity step | DLL clash | M5 uses ORT **CPU** EP only; both target CUDA 13 anyway |
| Exporter API drift (dynamo vs legacy) in torch 2.14 | `torch/trainer.py` | export failure | verify via docs at T7; parity check catches silent errors |
| `.part` leftovers / partial npz | `ferplus.py` | stale data | atomic rename; prepare writes to temp then renames |
| 80 % target not met by a small CNN | real run | missed goal | tune epochs/aug within the task; report honestly (RUN-01) |
| Crop scale 1.25 is an estimate | card | domain shift in M6 | stated as a policy value, tunable in R4 |
| `pyproject.toml`/`uv.lock`/`cli/app.py` conflicts with M1 | merge | conflict | additive edits only; lock regenerated on merge |

---

## Tech Decisions

| Decision | Choice | Rationale |
| -------- | ------ | --------- |
| FER+ label rule | Microsoft reference "majority" | literature-comparable; brief's "majority vote" |
| Mirror | HF `AutumnQiu/fer2013` (no Kaggle) | verified aligned; scriptable, no login |
| Torch CUDA | cu130 | ORT-gpu 1.32 = CUDA 13 |
| Prepared format | `.npz` per split + `manifest.json` | 57 MB, pure-numpy reader, fast |
| Preprocessing | normalisation + softmax inside the ONNX graph | single source of truth for M6 |
| Model card home | `learning.domain` (not the shared kernel) | written by learning, read by M6's adapter (allowed by the guard); avoids M1 conflicts in `shared/domain/__init__`. Proposed as a project convention at checkpoint 1 |
| Evaluation target | the exported ONNX via ORT, not the torch model | measures what ships |
| Trainer port takes arrays | `LabelledArrays`, not datasets | torch adapter knows nothing of datasets; `materialise` validates once |
| Augmentation | own GPU batch ops | no torchvision dependency; seeded |
| Task size | 8 tasks → executed inline (one batch) | skill rule: ≤ ~8 tasks, no workers |
