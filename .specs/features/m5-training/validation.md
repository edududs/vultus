# M5 — Expression Training Validation

**Date**: 2026-12-05
**Spec**: `.specs/features/m5-training/spec.md`
**Diff range**: `483c0bc..398d1a3` (8 commits, T1–T8, branch `m5-training`)
**Verifier**: independent sub-agent (author ≠ verifier); every number below was re-run, not copied from `tasks.md`.

## Verdict: ❌ FAIL (test strength) — behaviour verified correct

The implementation meets every acceptance criterion: I read the code, the gate passes, and the real run beats the
target (`vlts evaluate` reproduces **0.8738** test accuracy, the target is ≥ 0.80). The verdict is FAIL because the
discrimination sensor left **5 of 22 mutants alive**. Two of them (M18, M20) are on TRN-04 / EXP-01. The heavy
torch fixture never learns: validation accuracy is 0.1429 (= 1/7) in all 3 epochs and every prediction is `neutral`.
So the "best epoch kept" and "normalisation inside the graph" assertions pass whatever the code does. Every fix is
test-only, plus three spec-precision decisions.

---

## Gate Check

| Gate | Command | Result |
| ---- | ------- | ------ |
| Quick | `uv run poe check` | exit 0 — format, lint, pyright clean; **365 passed, 10 deselected** (11.7 s) |
| Coverage | `uv run poe coverage` | **95.44 %** (floor 87 %) — 365 passed. `cli/learning.py` 57 % fast-only (train/dataset commands are covered by heavy tests); `adapters/ferplus.py` 98 % |
| Heavy | `uv run poe heavy` | **10 passed**, 365 deselected (25.5 s) — real PyTorch on CPU + real FER+ data in `data/raw` |

- Tests collected after the feature: 375 (365 fast + 10 heavy). The diff adds 105 `def test_` functions; no
  test was deleted or weakened (only `tests/fakes.py` and `tests/test_port_conformance.py` gain lines).
- Skipped: none. Failures: none.

## Task Completion

| Task | Status | Notes |
| ---- | ------ | ----- |
| T1–T7 | ✅ Done | one Conventional Commit each, no AI trailer in any message of the range |
| T8 | ✅ Done | README matches the CLI. The real-run numbers sit in `tasks.md` (Execution log); this file restates them, verified |

---

## Spec-Anchored Acceptance Criteria

| AC | Spec-defined outcome | `file:line` — assertion | Result |
| -- | -------------------- | ----------------------- | ------ |
| LBL-01 | drop 1-votes; top wins only if > 50 % of the rest and is one of 7; else no-majority/contempt/unknown/not-a-face | `tests/learning/test_ferplus_labels.py:42` — 9 known rows incl. tie `[5,5,…]`→NO_MAJORITY, contempt/unknown/NF; `:49` `majority_label(others) == expected` (property); `:66` singles never change the outcome | ✅ PASS |
| DAT-01 | pinned files into `data/raw`, SHA-256 checked, mismatch deletes partial and names the file | `tests/learning/test_ferplus_source.py:154` — `match=r"sub/file\.bin"` + `not list(... .iterdir())`; `:174` failed download leaves nothing; real pins via `tests/learning/test_ferplus_real.py:26` `fetch(RAW)` | ✅ PASS |
| DAT-02 | present + right hash → no download | `test_ferplus_source.py:160` — opener `refuse` raises on any call; `:167` wrong hash re-downloads | ✅ PASS |
| DAT-03 | train/valid/test 48×48 uint8, labels in `tuple(Expression)` order, manifest kept/dropped, printed | `test_ferplus_source.py:73` pixels + labels per row; `:88` `kept_per_class == {...}`, `dropped == {...}`; `test_ferplus_real.py:26` exact spec table counts; `tests/test_cli_learning.py:44` printed `["train","28709","24941"]` (heavy) | ✅ PASS |
| DAT-04 | row-count mismatch or agreement < 0.5 → fail naming the split | `test_ferplus_source.py:107` `match="split valid"` (agreement 0.0); `:115` `match="split test"` (rows); real agreement `0.6 < a < 0.7` (`test_ferplus_real.py:32`) | ⚠️ GAP (minor): the 0.5 threshold is not pinned; M15 (0.5→0.2) survives |
| DAT-05 | prepared split is a `LabelledDataset` with `classes == tuple(Expression)` | `tests/learning/test_datasets.py:179` `dataset.classes == tuple(Expression)`; contract `TestNpzDataset` `:85`; `test_ferplus_source.py:82` | ✅ PASS |
| FLD-01 | every .png/.jpg/.jpeg (any case) labelled by folder, sorted relative path | `test_datasets.py:114` — labels `[HAPPY,HAPPY,SAD]` and pixels `[1,3,2]`, `.txt` and loose root file ignored | ✅ PASS |
| FLD-02 | non-expression sub-folder → fail naming it | `test_datasets.py:129` `match="happpy"` | ✅ PASS |
| FLD-03 | no image → "empty dataset" | `test_datasets.py:137` `match="empty dataset"` (empty root, empty `happy/`) | ✅ PASS |
| FLD-04 | undecodable file → reading it fails naming the file | `test_datasets.py:149` `match=r"broken\.png"` on `dataset[0]` (construction succeeds) | ✅ PASS |
| FLD-05 | classes = expressions with ≥ 1 image, in Expression order | `test_datasets.py:167` `== (ANGRY, HAPPY, SAD, NEUTRAL)` | ✅ PASS |
| SPL-01 | disjoint, covering, `round(n_c·f)` per class, never the last sample, seed-stable | `tests/learning/test_split.py:20` cover/disjoint; `:29` `== min(floor(n·f+0.5), n-1)` and `kept ≥ 1`; `:39` 2.5 → 3; `:46` same seed | ✅ PASS (spec-precision: "round" means half-up here, pinned by the test) |
| DSC-01 | contract on fake, prepared split, folder: len, indices, IndexError incl. negative, labels ∈ classes, Expression order, repeat reads equal | `test_datasets.py:42-76` contract class × `TestInMemoryDataset:79`, `TestNpzDataset:85`, `TestImageFolderDataset:95` (+ `TestSubset:101`) | ✅ PASS |
| TRN-01 | torch only in `learning/adapters`; `--help`/`--version` do not import torch | `tests/test_architecture.py:148` (vendor guard, allow-list); `tests/test_cli_learning.py:29` subprocess `stdout == "[]"` for torch/pyarrow/onnxruntime | ✅ PASS |
| TRN-02 | CPU, same seed + data → identical exported probabilities | `tests/learning/test_torch_trainer.py:42` `np.array_equal(a, b)` on ONNX outputs (heavy) | ✅ PASS |
| TRN-03 | `w_c = (N/(K·n_c))^p`, absent → 0, mean over present = 1, default p = 0.5 | `test_split.py:77` mean 1 / absent 0; `:86` formula; `:93` p = 0 → 1; default `p=0.5` at `src/vultus/learning/domain/training.py:21` | ⚠️ GAP (partial): the domain function is pinned, but its use in the loss is not; M22 (weights dropped from `CrossEntropyLoss`) survives |
| TRN-04 | kept checkpoint = best-validation epoch; test not read before training ends | ordering: `tests/learning/test_use_cases.py:155` log `[read:train, read:validation, fit, export, load, predict, read:test]` (M14 killed). Best epoch: `test_torch_trainer.py:56` | ❌ GAP: the best-epoch assertion is vacuous (fixture at chance, all epochs tie); M20 (last-epoch weights kept) survives. Spec-precision: FER+ `test.npz` is loaded into memory before `fit` (`src/vultus/cli/learning.py:167` → `src/vultus/learning/adapters/npz_dataset.py:21-26`), though not consulted until after export |
| EXP-01 | `models/expression/<name>.onnx`, input `faces` f32 `[N,1,48,48]` grey 0..255 dynamic N, output `scores` f32 `[N,7]` probabilities | `test_torch_trainer.py:67` names, dtypes, symbolic batch, dims, single file, `ExpressionPrediction(row)` (sum 1); path `tests/learning/test_onnx_and_store.py:54` | ⚠️ GAP (partial): interface and softmax pinned (M17 killed), but the "0..255 in" scaling is not; M18 (`/255` dropped from the graph) survives |
| EXP-02 | ORT vs torch agree on top-1 for **≥ 256** validation samples and within 1e-4, else `ExportMismatchError` | `test_use_cases.py:101` 5e-5 ok; `:105` 2e-4 rejected (`top-1 differs on 0`); `:110` top-1 flip rejected; `:190` mismatch → no card, test unread | ⚠️ GAP: the sample count is not pinned (M13 `PARITY_SAMPLES=1` survives), and `src/vultus/learning/application/training.py:77` silently uses < 256 when validation is smaller |
| EXP-03 | card next to model with schema, file + sha, I/O spec, class order, crop, grey + resize, provenance, test metrics | `tests/learning/test_model_card.py:52` exact `input`/`output`/`face_crop` dicts; `:83` provenance + metrics; `test_use_cases.py:169` card from the use case; `test_torch_trainer.py:91` `model_sha256 == sha256_of(file)` (heavy) | ✅ PASS |
| EXP-04 | class order ≠ `tuple(Expression)` or unknown schema → read fails | `test_model_card.py:148` reversed / truncated classes, schema `/2` → `InvalidValueError` (M08 killed) | ✅ PASS |
| EVL-01 | numpy-only `M[t,p]`, 7×7, Expression order, in `learning.domain` | `tests/learning/test_metrics.py:21` cell-by-cell property; domain purity enforced by `test_architecture.py` | ✅ PASS |
| EVL-02 | acc = trace/total; P/R/F1 definitions; 0/0 = 0; balanced acc + macro F1 over supported classes | `test_metrics.py:39` property; `:54` hand example (balanced over 3 classes); `:68` empty → 0 everywhere (M06, M07 killed) | ✅ PASS |
| EVL-03 | `vlts evaluate` scores the exported ONNX; prints acc, balanced acc, per-class P/R/F1/support, matrix | `tests/test_cli_learning.py:62` exact lines (`accuracy 0.8000`, neutral `1.0000 0.5000 0.6667 2`, matrix row); `:79` FER+ split | ✅ PASS |
| EVL-04 | empty dataset → clear failure | `test_use_cases.py:62` `EmptyDatasetError`; CLI errors `test_cli_learning.py:98` | ✅ PASS |
| EVL-05 | `vlts train` evaluates the exported model on test and records it in the card | `test_use_cases.py:169` `saved.test.confusion` from the ONNX scorer; `test_cli_learning.py:135` "mine.onnx on folder …: 7 samples" + `.json` written (heavy) | ✅ PASS (spec-precision: with no `--test-path`, the card's "test" is the validation set, `cli/learning.py:183-184`, labelled "validation (no test set given)") |
| RUN-01 | real FER+ run on the 4050 within 6 GB; report test acc, balanced acc, per-class recall; target ≥ 0.80 | verified below | ✅ PASS |

**Tally**: 27 ACs: **22 PASS, 5 GAP** (DAT-04, TRN-03, TRN-04, EXP-01, EXP-02). All 5 are test-strength gaps; the
code does the right thing on inspection and on the real run. Spec-precision flags: SPL-01 "round", TRN-04 "read",
EVL-05 folder without a test set, EXP-02 with fewer than 256 validation samples.

## Edge Cases

- [x] Interrupted download: a `.part` file is renamed only after the hash check (`ferplus.py:100-114`; tests `:154`, `:174`).
- [x] No torch: exit 1 with "uv sync --extra train" (`test_cli_learning.py:113`).
- [x] `--device cuda` without CUDA fails before any data is read (`trainer.py:40-42`; heavy `test_cli_learning.py:158`).
- [~] `--device auto` falls back to CPU (`trainer.py:38`), but the only notice is "training … on cpu"
  (`cli/learning.py:230`). There is no explicit fallback message, and no test covers it.
- [~] A class with 0 training samples gets weight 0 (`test_split.py:77`). Training with an absent class is not
  run end to end.
- [x] `--val-fraction` outside (0, 0.5] is rejected (`test_cli_learning.py:128`).
- [x] Colour or non-48 images become 48×48 grey (`test_datasets.py:157`: pure blue → 29).

---

## Discrimination Sensor

Method: copy the file to scratch, mutate it, run the **full fast suite**, and if the mutant survives that, also
run `poe heavy`. Then copy the original back. `git status --short` was empty afterwards. Sensor depth: P0-full
(22 manual mutants).

| # | File | Mutation | Tests | Result |
| - | ---- | -------- | ----- | ------ |
| M01 | `domain/ferplus.py:60` | majority `2*top <= sum` → `<` (exactly half wins) | `test_ferplus_labels.py:42` | ✅ killed (fast) |
| M02 | `domain/ferplus.py:58` | single votes kept (`> 1` → `> 0`) | `test_ferplus_labels.py:42` | ✅ killed (fast) |
| M03 | `domain/ferplus.py:44` | contempt kept (as angry) instead of dropped | `test_ferplus_labels.py:42` | ✅ killed (fast) |
| M04 | `domain/split.py:33` | holdout half-up → banker's `round()` | `test_split.py:39` | ✅ killed (fast) |
| M05 | `domain/split.py:59` | weights not renormalised to mean 1 | `test_split.py:77` | ✅ killed (fast) |
| M06 | `domain/metrics.py:16` | 0/0 → 1.0 | `test_metrics.py` | ✅ killed (fast) |
| M07 | `domain/metrics.py:93` | balanced accuracy over all 7 classes | `test_metrics.py:54` | ✅ killed (fast) |
| M08 | `domain/model_card.py:184` | reader stops checking class order | `test_model_card.py:148` | ✅ killed (fast) |
| M09 | `domain/model_card.py:72` | crop side from the shorter side | `test_model_card.py:185` | ✅ killed (fast) |
| M10 | `domain/model_card.py:59` | default crop scale 1.25 → 1.5 | `test_model_card.py:52` | ✅ killed (fast) |
| M11 | `application/training.py:51` | parity ignores top-1 disagreements | `test_use_cases.py:110` | ✅ killed (fast) |
| M12 | `application/training.py:24` | parity tolerance 1e-4 → 1e-3 | `test_use_cases.py:105` | ✅ killed (fast) |
| M13 | `application/training.py:23` | `PARITY_SAMPLES` 256 → 1 | fast + heavy | ❌ **survived** |
| M14 | `application/training.py:73` | test split materialised before `fit` | `test_use_cases.py:155` | ✅ killed (fast) |
| M15 | `adapters/ferplus.py:41` | `MIN_AGREEMENT` 0.5 → 0.2 | fast + heavy | ❌ **survived** |
| M16 | `adapters/ferplus.py:111` | hash mismatch keeps the partial file | `test_ferplus_source.py:154` | ✅ killed (fast) |
| M17 | `adapters/torch/network.py:55` | softmax removed from the exported graph | `test_torch_trainer.py:67` | ✅ killed (heavy) |
| M18 | `adapters/torch/network.py:55` | `/255` removed from the exported graph | fast + heavy | ❌ **survived** |
| M19 | `adapters/torch/trainer.py:128` | best epoch `>` → `>=` | `test_torch_trainer.py:56` | ✅ killed (heavy) — only because all 3 epochs tie at 1/7 |
| M20 | `adapters/torch/trainer.py:132` | `load_state_dict(best_state)` removed (last epoch kept) | fast + heavy | ❌ **survived** |
| M21 | `adapters/image_folder.py:39` | sort by file name, not relative path | `test_datasets.py:114` | ✅ killed (fast) |
| M22 | `adapters/torch/trainer.py:96` | class weights not passed to the loss | fast + heavy | ❌ **survived** |

**Result**: 17 of 22 killed (15 by the fast suite, 2 only by heavy), **5 survived** → ❌.

I traced the root cause of M18, M19 and M20 with a probe on the heavy fixture
(`TRAIN=shaded(8,0)`, `VALIDATION=shaded(3,1)`, `CONFIG epochs=3, batch 16, widths (8,16)`): the validation
accuracies are `[0.1429, 0.1429, 0.1429]`, `best_epoch = 1`, and all 21 predictions are class 6. A network that
has not learned cannot tell the right normalisation or checkpoint from a wrong one.

---

## Real Run (RUN-01) — independently verified, not retrained

| Check | Evidence | Result |
| ----- | -------- | ------ |
| Card hash = file hash | `sha256sum models/expression/ferplus-cnn.onnx` = `4ffd22b74893bbcb8bed476f6fcb741d5b9396e9eaede879be747604ff61b987` = card `model.sha256` | ✅ |
| `vlts evaluate` reproduces the card | `uv run vlts evaluate --model models/expression/ferplus-cnn.onnx` (exit 0): every metric and all 49 confusion cells equal the card's `test` section | ✅ |
| Target ≥ 0.80 on FER+ test (PrivateTest, majority, 3 137 faces) | accuracy **0.8738** | ✅ |
| VRAM within 6 GB (RTX 4050 Laptop, 6141 MiB total) | `runs/vram.log` 307 samples, peak **2993 MiB** total device use (idle baseline 1101 MiB → ~1.9 GB for training) | ✅ |
| Best epoch | `runs/ferplus-cnn.log`: max val acc 0.8829 at epochs 44 and 56. The strict `>` keeps the first (44); card `best_epoch 44`, `best_val_accuracy 0.88293` | ✅ |
| Provenance | 60 epochs, batch 128, lr 2e-3, wd 0.05, smoothing 0.1, p 0.5, seed 0, torch 2.14.1+cu130, device "NVIDIA GeForce RTX 4050 Laptop GPU" | ✅ |

| Metric | Value |
| ------ | ----- |
| accuracy | 0.8738 |
| balanced accuracy | 0.7786 |
| macro F1 | 0.7872 |

| Class | Precision | Recall | F1 | Support |
| ----- | --------- | ------ | -- | ------- |
| angry | 0.8061 | 0.8681 | 0.8360 | 273 |
| disgust | 0.5625 | **0.5000** (9/18) | 0.5294 | 18 |
| fear | 0.7463 | **0.6024** (50/83) | 0.6667 | 83 |
| happy | 0.9527 | 0.9239 | 0.9380 | 893 |
| sad | 0.7565 | 0.7604 | 0.7584 | 384 |
| surprise | 0.8908 | 0.9066 | 0.8986 | 396 |
| neutral | 0.8769 | 0.8890 | 0.8829 | 1090 |

The rare classes are the weak spot: disgust confuses with angry (7/18), and fear with surprise (17/83) and sad (9/83).
The overall target is met.

---

## Rules & Code Quality

| Check | Evidence | Result |
| ----- | -------- | ------ |
| Vendor SDKs only in `*/adapters/` + `cli/` | grep for `torch|onnx(runtime)|cv2|pyarrow|typer` imports outside them: none; `test_architecture.py:148` green | ✅ |
| No `Any` in `src/` | AST guard green; the only textual hit is a comment at `trainer.py:165` quoting a torch stub | ✅ |
| Vocabulary (AD-001) | `git diff 483c0bc..HEAD` added lines: no emotion/feeling/sentiment | ✅ |
| No data/weights committed | `git diff --name-only` has nothing under `data/ models/ runs/ outputs/`; `git ls-files` has no `.onnx/.pt/.pth/.npz/.parquet` | ✅ |
| Commit messages | 8 Conventional Commits, no AI trailer or mention | ✅ |
| Layering | ports are `Protocol`s in `application/ports.py`; heavy imports are lazy in `cli/learning.py`; domain is numpy-only | ✅ |
| Matches patterns / surgical | the deviations logged in `tasks.md` are reasonable and change no AC | ✅ |
| Tests map to ACs, non-shallow | yes, except the heavy torch fixture (see gaps 1–2) | ⚠️ |
| Guidelines | `AGENTS.md` (Hypothesis first, fakes, no mocks, heavy marker): followed | ✅ |

---

## Ranked Gaps → Fix Tasks

1. **TRN-04 best-epoch weights untested (M20)**. `tests/learning/test_torch_trainer.py:24-33,56-64`. The fixture
   stays at chance, so `predict` accuracy equals `best_val_accuracy` for any epoch's weights.
   *Fix:* make the fixture learn (e.g. a larger shade gap, less noise, more epochs or a higher LR) and assert val
   accuracy is above chance. Then assert the kept weights reproduce the *best* epoch's accuracy where it differs
   from the last epoch's (e.g. a validation set that peaks early). — Major
2. **EXP-01 in-graph 0..255 scaling untested (M18)**. `src/vultus/learning/adapters/torch/network.py:55`;
   `test_torch_trainer.py:67`. Parity compares `Deployable` with itself, so a train/deploy normalisation skew goes
   unseen. *Fix:* with a trained (or seeded) net, assert that the ONNX output on raw uint8 pixels equals
   `softmax(net((x/255 - mean)/std))` computed independently, using the `mean`/`std` from `fit`. — Major
3. **EXP-02 sample count (M13)**. `src/vultus/learning/application/training.py:23,77` takes
   `validation.images[:256]` and silently uses fewer when validation is smaller. *Fix:* record the batch size that
   `ScriptedTrainer.predict` receives and assert it is ≥ 256 (or `len(validation)`). Then decide in the spec whether
   validation < 256 should fail or "use all". — Minor
4. **TRN-03 weights unused in the loss go undetected (M22)**. `src/vultus/learning/adapters/torch/trainer.py:95-96`.
   *Fix:* extract the loss construction into a small function (`counts, config → CrossEntropyLoss`) and assert its
   `weight` equals `class_weights(counts, p)`; or run a heavy test with an absent class. — Minor
5. **DAT-04 threshold unpinned (M15)**. `src/vultus/learning/adapters/ferplus.py:41`;
   `tests/learning/test_ferplus_source.py:107` only checks agreement 0.0. *Fix:* add one synthetic split at 1/3
   agreement (must fail) and one at exactly 0.5 (must pass). — Minor
6. **Spec-precision — TRN-04 "read"**. The FER+ `test.npz` is loaded into memory when the job is built
   (`cli/learning.py:167`, `npz_dataset.py:21-26`), before `fit`. It is not consulted until after export.
   *Fix:* load `NpzLabelledDataset` lazily, or reword the AC as "not consulted". — Minor
7. **Spec-precision — EVL-05 folder without `--test-path`**. The card's test metrics are then the validation
   (checkpoint-selection) set (`cli/learning.py:183-184`). It is labelled honestly, but the spec says nothing.
   *Fix:* record the decision in the spec and/or print a warning. — Cosmetic
8. **Edge case — `--device auto` "say so"**. There is no explicit fallback message and no test
   (`trainer.py:37-38`, `cli/learning.py:230`). *Fix:* print "CUDA not available — training on CPU" when auto
   resolves to CPU, and add a fast test. — Cosmetic

## Requirement Traceability Update (proposed; `spec.md` left untouched by the Verifier)

| Requirement | New status |
| ----------- | ---------- |
| LBL-01, DAT-01..03, DAT-05, FLD-01..05, SPL-01, DSC-01, TRN-01, TRN-02, EXP-03, EXP-04, EVL-01..05, RUN-01 | ✅ Verified |
| DAT-04, TRN-03, TRN-04, EXP-01, EXP-02 | ⚠️ Behaviour verified, tests need strengthening (gaps 1–5) |

## Summary

**Overall**: ❌ Not ready by the sensor rule (5 survivors). The shipped behaviour and the model are verified.
**Spec-anchored check**: 22/27 ACs matched with discriminating tests; 5 test-strength gaps; 4 spec-precision flags.
**Sensor**: 17/22 killed.
**Gate**: check exit 0 (365 passed) · coverage 95.44 % · heavy 10/10.
**Real run**: test accuracy 0.8738 ≥ 0.80, balanced 0.7786, disgust recall 0.500, fear recall 0.602, SHA-256 matches,
peak VRAM 2993 MiB.
**Next steps**: fix tasks for gaps 1–5 (tests only), spec decisions for 3, 6 and 7, then re-verify (iteration 1 of 3).
