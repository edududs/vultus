# M5 — Expression Training Tasks

## Execution Protocol (MANDATORY -- do not skip)

Implement these tasks with the `tlc-spec-driven` skill: **activate it by name and follow its Execute flow and
Critical Rules.** Do not search for skill files by filesystem path. The skill is the source of truth for the full
flow (per-task cycle, sub-agent delegation, adequacy review, Verifier, discrimination sensor).

**If the skill cannot be activated, STOP and tell the user — do not proceed without it.**

---

**Design**: `.specs/features/m5-training/design.md`
**Status**: Executed (T1–T8 committed; Verifier pending) — 8 tasks, one batch → executed inline by the milestone master; Verifier = fresh sub-agent.

---

## Test Coverage Matrix

> Guidelines found: `AGENTS.md` (Hypothesis first, fakes in `tests/fakes.py`, no mocks, `heavy` marker),
> `.specs/STATE.md` AD-010, `pytest.toml`, `poe_tasks.toml`, `.coveragerc` (floor 87 %), brief ("heavy for anything
> needing the real dataset, GPU or torch").

| Code Layer | Required Test Type | Coverage Expectation | Location Pattern | Run Command |
| ---------- | ------------------ | -------------------- | ---------------- | ----------- |
| `learning.domain` | unit (Hypothesis properties first) | all branches; 1:1 to LBL/SPL/TRN-03/EVL-01..02/EXP-03..04 ACs; every edge case | `tests/learning/test_*.py` | `uv run poe test` |
| `learning.application` | unit with hand-written fakes | every use-case path incl. errors (EVL-04, EXP-02, TRN-04 ordering) | `tests/learning/test_*.py` | `uv run poe test` |
| `learning.adapters` (npz, folder, ferplus, onnx, store) | integration on synthetic files in `tmp_path` (fast) + contract suite (DSC-01) | happy + every listed error path | `tests/learning/test_*.py` | `uv run poe test` |
| `learning.adapters.torch` | integration, `@pytest.mark.heavy`, CPU tiny synthetic data | TRN-02, EXP-01, EXP-02 end to end | `tests/learning/test_torch_*.py` | `uv run poe heavy` |
| real dataset | `@pytest.mark.heavy` | DAT-03 counts = spec table | `tests/learning/test_ferplus_real.py` | `uv run poe heavy` |
| `cli/learning.py` | integration via `typer.testing.CliRunner` / subprocess | options, errors, TRN-01 (no torch on `--help`) | `tests/test_cli_learning.py` | `uv run poe test` |
| build config | none | build gate only | — | `uv run poe check` |

## Gate Check Commands

| Gate Level | When to Use | Command |
| ---------- | ----------- | ------- |
| Quick | every task | `uv run poe check` |
| Full | tasks touching torch / real data (T5, T7) | `uv run poe check && uv run poe heavy` |
| Build | end of milestone | `uv run poe check && uv run poe coverage && uv run poe heavy` |

---

## Execution Plan

```
Phase 1 (foundation):  T1 → T2 → T3
Phase 2 (data):        T4 → T5
Phase 3 (training):    T6 → T7 → T8
```

---

## Task Breakdown

### T1: Build — train extra, CUDA 13 torch, heavy task

**What**: `train` extra (torch, onnx, onnxscript, onnxruntime-gpu, pyarrow), cu130 index + source, `opencv-python`
runtime dep, dev group `vultus[train]`, `.coveragerc` omit `*/adapters/torch/*` (commented), poe `heavy` task;
`uv lock && uv sync`; prove `torch.cuda.is_available()` and ORT providers in a one-off command.
**Where**: `pyproject.toml`, `uv.lock`, `.coveragerc`, `poe_tasks.toml` **Depends on**: — **Requirement**: TRN-01 (infra)
**Done when**: [x] gate green, existing 100 % of tests pass [x] `torch 2.14.1+cu130`, CUDA true on the 4050 [x] edits additive only
**Tests**: none (build gate) **Gate**: quick
**Commit**: `build(learning): add the train extra with CUDA 13 torch and a heavy test task`

### T2: Domain — labels, arrays, split, weights, config

**What**: `ferplus.py` (`majority_label`, `DropReason`), `arrays.py` (`LabelledArrays`, `MODEL_SIDE`), `split.py`
(`stratified_holdout`, `class_weights`), `training.py` (`TrainingConfig`, `EpochReport`, `TrainingSummary`); exports.
**Where**: `src/vultus/learning/domain/` **Depends on**: T1 **Requirement**: LBL-01, SPL-01, TRN-03
**Done when**: [x] properties: majority = reference rule incl. ties/zero/singles; holdout disjoint + covering + per-class
size + seed-stable + never empties a class; weights mean 1 / absent 0 / power 0 → all 1 [x] invalid inputs raise
`InvalidValueError` [x] gate green
**Tests**: unit **Gate**: quick
**Commit**: `feat(learning): add FER+ majority labels, labelled arrays, stratified split and class weights`

### T3: Domain — metrics and model card

**What**: `metrics.py` (`ConfusionMatrix` + metrics), `model_card.py` (`ExpressionModelCard`, `ModelInputSpec`,
`FaceCropPolicy.crop_box`, `CardMetrics`, `TrainingProvenance`, JSON dict round-trip).
**Where**: `src/vultus/learning/domain/` **Depends on**: T2 **Requirement**: EVL-01, EVL-02, EXP-03, EXP-04
**Done when**: [x] properties: matrix sums to N, diag/trace, 0/0 → 0, balanced/macro over supported classes [x] card
round-trips; wrong schema / class order / missing field rejected naming the field [x] crop box square, centred, side
= 1.25·max [x] gate green
**Tests**: unit **Gate**: quick
**Commit**: `feat(learning): add the confusion matrix and the expression model card`

### T4: Dataset adapters and the LabelledDataset contract suite

**What**: `NpzLabelledDataset` + `save_split`, `ImageFolderDataset`, `application/datasets.py` (`materialise`,
`Subset`), `DatasetError`; one contract class run against `InMemoryLabelledDataset`, npz and folder adapters.
**Where**: `learning/adapters/{npz_dataset,image_folder}.py`, `learning/application/datasets.py`, `tests/learning/`
**Depends on**: T3 **Requirement**: FLD-01..05, DSC-01, DAT-05
**Done when**: [x] contract suite green on 3 implementations [x] folder: bad name, empty root, undecodable file, colour
& non-48 images resized grey, case-insensitive extensions, sorted order [x] `materialise` rejects non-48 grey [x] gate green
**Tests**: integration (fast, synthetic `tmp_path` images) **Gate**: quick
**Commit**: `feat(learning): add npz and image-folder datasets with a LabelledDataset contract suite`

### T5: FER+ fetch + prepare, `vlts dataset ferplus`

**What**: `adapters/ferplus.py` (pinned files, atomic hashed download, parquet+CSV → npz + manifest, alignment
sentinel); `cli/learning.py` with `register(app)` + `dataset ferplus`; 2 lines in `cli/app.py`.
**Where**: `learning/adapters/ferplus.py`, `cli/learning.py`, `cli/app.py` **Depends on**: T4 **Requirement**: DAT-01..04, TRN-01 (`--help` light)
**Done when**: [x] fast: `file://` downloads — hash ok / mismatch deletes `.part` / present-skip; synthetic parquet +
CSV → counts, drop reasons, misalignment rejected [x] heavy: real run reproduces the spec counts table [x] `vlts --help`
does not import torch/pyarrow/onnxruntime (subprocess) [x] gate + heavy green
**Tests**: integration + heavy **Gate**: full
**Commit**: `feat(learning): fetch and prepare FER2013 with FER+ majority labels`

### T6: Ports, use cases, ONNX scorer, model store, `vlts evaluate`

**What**: ports `ExpressionTrainer`, `ExpressionScorer`, `ModelStore`; `evaluation.evaluate`, `training.train_model`
(parity, ordering), errors; `OnnxExpressionScorer`, `FileModelStore`; fakes; `vlts evaluate`.
**Where**: `learning/application/`, `learning/adapters/{onnx_scorer,model_store}.py`, `tests/fakes.py`, `cli/learning.py`
**Depends on**: T5 **Requirement**: EVL-03, EVL-04, EXP-02, TRN-04, EVL-05 (use-case part)
**Done when**: [x] fakes: empty dataset error; parity mismatch (Δ and top-1) → `ExportMismatchError`, no card; test
dataset untouched until after export (recording fake) [x] ORT scorer on an `onnx.helper`-built model [x] `vlts evaluate`
prints accuracy, balanced accuracy, per-class P/R/F1/support, matrix [x] gate green
**Tests**: unit + integration (fast) **Gate**: quick
**Commit**: `feat(learning): add training and evaluation use cases with an ONNX scorer`

### T7: Torch trainer adapter and `vlts train`

**What**: `adapters/torch/{network,augment,trainer}.py` implementing `ExpressionTrainer`; `vlts train` (sources,
split, device, card).
**Where**: `learning/adapters/torch/`, `cli/learning.py` **Depends on**: T6 **Requirement**: TRN-01, TRN-02, EXP-01, EVL-05
**Done when**: [x] heavy CPU: same seed → identical probabilities; ONNX input/output names, dtypes, dynamic batch;
parity passes; card written with sha256 matching the file [x] `vlts train --source folder` heavy smoke on synthetic
images [x] missing-torch/`--device cuda` errors (fast) [x] gate + heavy green
**Tests**: heavy integration + fast CLI **Gate**: full
**Commit**: `feat(learning): train the expression CNN with PyTorch and export it to ONNX`

### T8: README training guide + real FER+ run

**What**: README "Train the expression model" section (extra install, three commands, card contract, own-folder
path, licensing note); run the real FER+ training on the 4050, tune within the design if < 80 %; record results in
`validation.md` (no artifacts committed).
**Where**: `README.md` **Depends on**: T7 **Requirement**: RUN-01, Goals
**Done when**: [x] README accurate to the CLI [x] real run finished: test accuracy, balanced accuracy, per-class recall, VRAM peak recorded [x] gate green
**Tests**: none (docs) **Gate**: build
**Commit**: `docs: explain how to train and evaluate the expression model`

---

## Validation tables

| Task | Scope | Granularity |
| ---- | ----- | ----------- |
| T1 | build config | ✅ |
| T2 | 4 small cohesive domain modules (one context layer) | ⚠️ cohesive |
| T3 | 2 domain modules | ✅ |
| T4 | 2 adapters + 1 small use-case module + contract suite | ⚠️ cohesive (contract needs both) |
| T5 | 1 adapter + CLI entry | ✅ |
| T6 | ports + 2 use cases + 2 small adapters (needed to test the CLI) | ⚠️ cohesive |
| T7 | torch adapter package + CLI command | ✅ |
| T8 | docs + run | ✅ |

| Task | Depends on (body) | Diagram | Status |
| ---- | ----------------- | ------- | ------ |
| T1 | — | — | ✅ |
| T2 | T1 | T1→T2 | ✅ |
| T3 | T2 | T2→T3 | ✅ |
| T4 | T3 | T3→T4 | ✅ |
| T5 | T4 | T4→T5 | ✅ |
| T6 | T5 | T5→T6 | ✅ |
| T7 | T6 | T6→T7 | ✅ |
| T8 | T7 | T7→T8 | ✅ |

| Task | Layer | Matrix requires | Task says | Status |
| ---- | ----- | --------------- | --------- | ------ |
| T1 | build | none | none | ✅ |
| T2, T3 | domain | unit | unit | ✅ |
| T4 | adapters + application | integration | integration | ✅ |
| T5 | adapters + cli | integration + heavy | integration + heavy | ✅ |
| T6 | application + adapters + cli | unit + integration | unit + integration | ✅ |
| T7 | torch adapters + cli | heavy + integration | heavy + fast CLI | ✅ |
| T8 | docs | none | none | ✅ |

## Execution log

| Task | Commit | Notes |
| ---- | ------ | ----- |
| T1–T8 | `483c0bc..HEAD` (one commit per task) | gate green at every commit; `poe heavy` 10/10 after T7 |

Real run (T8, `uv run vlts train`, defaults, seed 0, RTX 4050 Laptop 6 GB): 60 epochs × ~10 s (598 s), best
epoch 44 (val 0.8829), peak GPU memory 2993 MiB with 1101 MiB idle desktop baseline (~1.9 GB for training).
FER+ test (3137): accuracy **0.8738**, balanced accuracy 0.7786, macro F1 0.7872; recall angry 0.868, disgust
**0.500** (9/18), fear **0.602** (50/83), happy 0.924, sad 0.760, surprise 0.907, neutral 0.889. Re-running gave a
byte-identical model (sha256 `4ffd22b7…`). `vlts evaluate` on the exported file reproduces the card's metrics.

Deviations from design.md (none changes a spec requirement):

- `pyarrow-stubs` added to the dev group; three pyarrow calls still carry a reasoned
  `pyright: ignore[reportUnknownMemberType]` (the stub leaves `IO[...]` unparametrised).
- New errors `ModelLoadError` (unloadable ONNX file) and `DeviceUnavailableError` (`--device cuda` without CUDA),
  both `VultusError`s so the CLI turns them into a one-line `error:` and exit 1.
- `ExpressionTrainer` gained a `versions` property (feeds the card's provenance); `learning/adapters/files.py`
  holds the shared `sha256_of`.
- `torch.onnx.export(dynamo=True, external_data=False, verbose=False)`: one self-contained `.onnx`; verbose
  off because its emoji progress lines crash a cp1252 Windows console.
- On Windows `CUDA_VISIBLE_DEVICES=""` does not hide the GPU; the fail-fast test uses `-1`.

### Verification fix 1 (Verifier FAIL, `dca8dc6`: 5 of 22 mutants survived)

- Heavy torch tests now train on learnable data (val 0.857 vs 1/7 chance) with a seed whose best epoch (7) is not
  the last (8), asserted as a premise; the deployable's `/255 → normalise → softmax` checked against an independent
  formula; the loss built by a new `weighted_loss()` asserted to carry `class_weights(...)` (M18, M20, M22).
- Parity sample count asserted through the fake (`predict:256` on 300 validation samples) (M13); FER+ alignment
  threshold pinned at exactly 0.5 (pass) and 1/3 (fail) (M15). The five mutants re-run: all killed.
- `vlts train` warns when `--device auto` falls back to the CPU and when a folder run has no `--test-path`.
- Spec precision: TRN-04 (no test sample read through the port before export; opening the file up front is
  allowed), EXP-02 (`min(256, |validation|)` samples), EVL-05 (folder run without a test set).

### Verification fix 2 (re-verification `11f35d9`: M19, M26 survived)

- Tie rule moved to a pure domain function `is_better(candidate, best)` (strictly higher; the earlier epoch wins a
  tie, as in the real run's 0.8829 tie at epochs 44/56), with Hypothesis properties; the trainer uses it (M19).
- The fake trainer records the batches it predicts; the parity test asserts it received exactly the first 256
  validation images (M26). Both mutants re-run: killed.
