# M5 — Expression Training Specification

**Brief**: `brief.md` (binding) · **Project**: FR-07, NFR-03/05/06/07 · **Decisions**: AD-001..AD-012

## Problem Statement

M6 must classify the expression of every visible face, but Vultus has no expression model and no way to
make one. M5 delivers a reproducible path from public data (FER2013 images + FER+ labels) **or the user's
own labelled image folder** to an ONNX classifier plus a machine-readable model card that fixes the
preprocessing contract M6 must obey.

## Goals

- [ ] `vlts dataset ferplus` → `vlts train` → `vlts evaluate` runs end to end on a clean clone (with the `train` extra).
- [ ] The exported model reaches **≥ 80 % top-1 accuracy on the FER+ test split** (PrivateTest, majority labels) — reported honestly if not.
- [ ] The same training code trains from a `<root>/<expression>/*.png` folder ("train your own", R4).
- [ ] The ONNX model and its card are everything M6 needs: no mapping table, no guessed normalisation.

## Out of Scope

| Feature | Reason |
| ------- | ------ |
| Inference in the live pipeline, temporal smoothing | M6 |
| `vlts collect` (own webcam dataset), fine-tuning, real-world eval | R4 |
| Synthetic FFER domain-shift experiment | R5 |
| `vlts models pull` / hosting pretrained expression weights | M2 (FR-10) — M5 only records the SHA-256 in the card |
| ONNX Runtime CUDA EP wiring | M2 (M5 scores with ORT on CPU; the model is tiny) |
| Hyper-parameter search, ensembles, test-time augmentation | Single model, single pass: what M6 will run |
| Face alignment by landmarks | M4/M6; the card states "upright, not aligned" (FER2013 is not aligned) |

---

## Verified facts (checkpoint 1)

| Fact | Evidence | Consequence |
| ---- | -------- | ----------- |
| HF `AutumnQiu/fer2013` @ `9c0267a` rows line up with FER+ `fer2013new.csv` @ `ae2128a` | split sizes 28 709 / 3 589 / 3 589 = Training / PublicTest / PrivateTest; first train image starts `70 80 82 72` like `fer2013.csv` row 0; original-label vs FER+ majority agreement **0.658 / 0.654 / 0.656** aligned vs **0.18** shuffled; `valid`↔PrivateTest 0.184 (so `valid` = PublicTest, `test` = PrivateTest) | Use the HF mirror; **no Kaggle fallback**. Keep an agreement sentinel in the preparer |
| HF images are 48×48 PNG stored as RGB with R = G = B | checked every test image | Decode as greyscale, lossless |
| `onnxruntime-gpu` 1.32.0 targets **CUDA 13** (`nvidia-cuda-runtime~=13.0`, `nvidia-cudnn-cu13`) | PyPI metadata | Torch from the **cu130** index (`torch 2.14.1+cu130` cp313 win wheel exists); driver 621.40 = CUDA 13.5 ✓ |
| FER+ "majority" rule (Microsoft reference `src/ferplus.py::_process_data`) | votes of 1 are dropped as outliers; the top class wins only with **> 50 %** of the remaining votes, else "unknown" | Adopted verbatim (LBL-01) |

FER+ majority counts (7 classes kept; contempt / unknown / NF / no-majority dropped):

| Split | kept | angry | disgust | fear | happy | sad | surprise | neutral | no-majority | contempt | unknown | NF |
| ----- | ---- | ----- | ------- | ---- | ----- | --- | -------- | ------- | ----------- | -------- | ------- | -- |
| train (Training) | 24 941 | 2 100 | 119 | 532 | 7 287 | 3 014 | 3 149 | 8 740 | 3 423 | 119 | 76 | 150 |
| valid (PublicTest) | 3 186 | 287 | 24 | 62 | 865 | 351 | 415 | 1 182 | 367 | 13 | 13 | 10 |
| test (PrivateTest) | 3 137 | 273 | 18 | 83 | 893 | 384 | 396 | 1 090 | 410 | 16 | 10 | 16 |

---

## Assumptions & Open Questions

| Assumption / decision | Chosen default | Rationale | Confirmed? |
| --------------------- | -------------- | --------- | ---------- |
| "FER+ majority vote" meaning | Microsoft's reference rule (drop single votes, strict > 50 %), not plain plurality | Comparable with the literature's FER+ "majority" numbers; plurality would keep ~1.8 k more noisy train rows | y (brief allows; flagged at checkpoint 1) |
| Splits | train = Training, validation (checkpoint selection) = PublicTest, test (reported once) = PrivateTest | FER+ convention; test never influences training | y |
| Folder datasets without a validation folder | stratified hold-out (`--val-fraction`, default 0.1, seeded) | "train your own" must work from one folder | y |
| Normalisation and softmax | **baked into the ONNX graph**: input = grey pixels 0..255 as float32, output = probabilities | M6 cannot drift from training; `ExpressionPrediction` takes the output as is | y |
| Face-crop policy for M6 | square crop centred on the face box, side = 1.25 × max(w, h), border replicated, no alignment | FER2013 faces are centred and fill most of the 48×48 tile with a small margin; R4 will measure it on real crops | y (estimate, R4 tunes) |
| Grey conversion | ITU-R BT.601 luma (`cv2.COLOR_BGR2GRAY`) from BGR, `INTER_AREA` resize to 48×48 | Same as OpenCV frames in M1/M6 | y |
| Torch tests | `heavy` (brief); the torch adapter package is omitted from fast coverage | Fast gate stays torch-free at runtime; NFR-05 floor stays meaningful | flagged at checkpoint 1 |
| Determinism | bit-identical weights for the same seed **on CPU**; on CUDA "seeded" (cuDNN deterministic, no benchmark) | GPU kernels are not all bitwise reproducible | y |

**Open questions:** none — all resolved or logged above.

---

## User Stories

### P1: Prepare FER+ ⭐ MVP

**User Story**: As a visitor, I want one command that downloads FER2013 + FER+ and prepares labelled splits so
that I can train without hunting for files.

**Acceptance Criteria**:

1. **LBL-01** WHEN FER+ votes for one image are reduced THEN the system SHALL drop single votes, and return the
   top class only if it holds > 50 % of the remaining votes and is one of the 7 expressions; otherwise it SHALL
   return the drop reason (`no-majority`, `contempt`, `unknown`, `not-a-face`).
2. **DAT-01** WHEN `vlts dataset ferplus` runs THEN the system SHALL download the three pinned parquet files and
   the pinned FER+ CSV into `data/raw/`, verifying each file's SHA-256; a mismatch SHALL delete the partial file
   and fail naming the file.
3. **DAT-02** WHEN the files are already present with the right SHA-256 THEN the system SHALL not download them again.
4. **DAT-03** WHEN preparing THEN the system SHALL write `train`, `valid`, `test` splits (48×48 uint8 grey, labels in
   `tuple(Expression)` order) and a `manifest.json` with kept-per-class and dropped-per-reason counts, and print them.
5. **DAT-04** WHEN a split's row count differs from FER+ or the original-label/FER+ agreement of a split is < 0.5
   THEN preparation SHALL fail with a message naming the split (alignment sentinel; aligned ≈ 0.65, shuffled ≈ 0.18).
6. **DAT-05** WHEN a prepared split is loaded THEN it SHALL be a `LabelledDataset` with `classes == tuple(Expression)`.

**Independent Test**: synthetic mini parquet + CSV in `tmp_path` → prepared splits with the expected counts (fast);
real download + counts table above (heavy).

### P1: Train from a labelled image folder ⭐ MVP

**User Story**: As a visitor, I want to train on my own `<root>/<expression>/*.png` folder with the same code.

**Acceptance Criteria**:

1. **FLD-01** WHEN a root holds sub-folders named after `Expression` values THEN the dataset SHALL expose every
   `.png/.jpg/.jpeg` file (case-insensitive) as a sample labelled by its folder, in a deterministic order (sorted relative path).
2. **FLD-02** WHEN a sub-folder name is not an `Expression` value THEN construction SHALL fail naming it.
3. **FLD-03** WHEN the root holds no image THEN construction SHALL fail ("empty dataset").
4. **FLD-04** WHEN a file cannot be decoded THEN reading that sample SHALL fail naming the file.
5. **FLD-05** `classes` SHALL be the expressions that have ≥ 1 image, in `Expression` order.
6. **SPL-01** WHEN no validation set is given THEN a seeded stratified hold-out of `val-fraction` SHALL be used:
   disjoint, covering every index, `round(n_c × fraction)` per class but never the last sample of a class; same seed → same split.
7. **DSC-01** A `LabelledDataset` contract suite SHALL run against the fake, the prepared-split adapter and the
   image-folder adapter: length, valid indices, `IndexError` outside `[0, len)` (negative included), labels within
   `classes`, `classes` in `Expression` order, repeated reads equal.

**Independent Test**: synthetic coloured squares written to `tmp_path/<expr>/` → contract suite green, `vlts train
--source folder` heavy smoke on CPU.

### P1: Train, export and describe the model ⭐ MVP

**User Story**: As the author, I want `vlts train` to produce an ONNX model and a model card M6 can obey.

**Acceptance Criteria**:

1. **TRN-01** Training SHALL use PyTorch only inside `learning/adapters` (AD-005, arch guard); `vlts --help` and
   `vlts --version` SHALL NOT import `torch`.
2. **TRN-02** WHEN trained twice on CPU with the same seed and data THEN the exported probabilities SHALL be identical.
3. **TRN-03** Class imbalance SHALL be handled with class weights `w_c = (N / (K · n_c))^p` (default `p = 0.5`,
   classes with `n_c = 0` → weight 0, mean weight over present classes = 1).
4. **TRN-04** The checkpoint kept SHALL be the epoch with the best validation accuracy (the first, on ties); no
   test-split sample SHALL be read through the dataset port before the model is exported and its parity proven.
   (A prepared `.npz` split may be opened and validated up front, so a bad file fails before a long run.)
5. **EXP-01** Export SHALL write `models/expression/<name>.onnx` with input `faces` float32 `[N, 1, 48, 48]`
   (grey 0..255, dynamic N) and output `scores` float32 `[N, 7]` = probabilities in `tuple(Expression)` order.
6. **EXP-02** WHEN exported THEN ONNX Runtime (CPU) and PyTorch SHALL agree on top-1 for every sample of the first
   `min(256, |validation|)` validation samples and on every probability within 1e-4; otherwise export SHALL fail
   (`ExportMismatchError`).
7. **EXP-03** A card `models/expression/<name>.json` SHALL sit next to the model with: schema version, model file
   name + SHA-256, input/output spec, class order (= `tuple(Expression)` values, AD-012), face-crop policy, grey
   conversion + resize, training provenance (dataset, seed, epochs, best epoch, versions) and test metrics.
8. **EXP-04** WHEN a card is read whose class order differs from `tuple(Expression)` or whose schema is unknown
   THEN reading SHALL fail (fail fast for M6).

**Independent Test**: heavy CPU smoke on synthetic data → ONNX + card; parity check; card round-trip (fast).

### P1: Evaluate ⭐ MVP

**User Story**: As the author, I want accuracy, per-class precision/recall and a confusion matrix for any model on any dataset.

**Acceptance Criteria**:

1. **EVL-01** The confusion matrix SHALL be pure numpy in `learning.domain`: `M[t, p]` counts samples of true class
   `t` predicted `p`, 7×7 in `Expression` order.
2. **EVL-02** accuracy = trace / total; precision_c = M[c,c] / column c sum; recall_c = M[c,c] / row c sum; F1 the
   harmonic mean; any 0/0 SHALL be 0.0; balanced accuracy = mean recall over classes with support > 0; macro F1 over the same classes.
3. **EVL-03** `vlts evaluate --model M.onnx --source ferplus|folder [--path P] [--split test]` SHALL score the
   **exported ONNX** (what M6 ships) and print accuracy, balanced accuracy, per-class P/R/F1/support and the matrix.
4. **EVL-04** WHEN the dataset is empty THEN evaluation SHALL fail with a clear message.
5. **EVL-05** `vlts train` SHALL end by evaluating the exported model on the test split (FER+ test, or `--test-path`
   for folders) and record the result in the card. A folder run without `--test-path` SHALL warn, and its card's
   test split SHALL read "validation (no test set given)".

**Independent Test**: Hypothesis properties on the matrix and metrics (fast); `vlts evaluate` on a tiny ONNX built
with `onnx.helper` (fast).

### P2: Real training run

1. **RUN-01** A real FER+ run on the RTX 4050 SHALL finish within 6 GB VRAM and report test accuracy, balanced
   accuracy and per-class recall at checkpoint 2 (target ≥ 80 % accuracy).

---

## Edge Cases

- WHEN a parquet download is interrupted THEN the `.part` file SHALL not be mistaken for a complete one (atomic rename after hash check).
- WHEN `torch` is not installed THEN `vlts train` SHALL exit non-zero with "install the train extra: `uv sync --extra train`".
- WHEN `--device cuda` is requested without CUDA THEN training SHALL fail fast; `--device auto` SHALL fall back to CPU and say so.
- WHEN a class has zero samples in the training set THEN its weight SHALL be 0 and training SHALL still run (7 outputs always).
- WHEN `--val-fraction` is outside `(0, 0.5]` THEN the CLI SHALL reject it.
- WHEN a dataset sample is colour (`H×W×3`, BGR) or not 48×48 THEN it SHALL be converted with the card's grey conversion and resize.

## Implicit-requirement sweep

| Dimension | Resolution |
| --------- | ---------- |
| Input validation & bounds | config value object validated (epochs ≥ 1, batch ≥ 1, lr > 0, fraction in (0, 0.5], power in [0, 1]); folder names (FLD-02) |
| Failure / partial failure | atomic downloads (DAT-01), parity failure (EXP-02), alignment sentinel (DAT-04) |
| Idempotency / retry | DAT-02; re-running prepare overwrites outputs deterministically; train overwrites `<name>.*` |
| Auth / rate limits | N/A because sources are public, unauthenticated, one-off downloads |
| Concurrency / ordering | N/A because training is a single process; data order fixed by seed |
| Data lifecycle | data/ models/ runs/ git-ignored (AD-002); nothing redistributed |
| Observability | per-epoch line (loss, val acc, seconds); manifest + card persist the numbers |
| External-dependency failure | download errors surface with the URL; missing torch/CUDA handled (edge cases) |
| State transitions | N/A because there is no long-lived state machine |

## Requirement Traceability

| ID | Story | Status |
| -- | ----- | ------ |
| LBL-01, DAT-01..05 | P1 Prepare FER+ | In Tasks |
| FLD-01..05, SPL-01, DSC-01 | P1 Image folder | In Tasks |
| TRN-01..04, EXP-01..04 | P1 Train/export | In Tasks |
| EVL-01..05 | P1 Evaluate | In Tasks |
| RUN-01 | P2 Real run | In Tasks |

**Coverage:** 27 total, 27 mapped to tasks.

## Success Criteria

- [ ] `uv run poe check` exits 0; `uv run poe coverage` ≥ 87 %; `uv run poe heavy` green on the 4050.
- [ ] FER+ test accuracy of the exported ONNX ≥ 80 % (or the honest number and why).
