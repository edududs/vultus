# M5 — Expression Training Validation

**Date**: 2026-12-05
**Spec**: `.specs/features/m5-training/spec.md` (as amended in `bb9c676`; unchanged since)
**Diff range**: `483c0bc..e5125ad` (T1–T8 + fix rounds 1–2, branch `m5-training`)
**Verifier**: independent sub-agent (author ≠ verifier); every number below was re-run, not copied from `tasks.md`.
**Iteration**: re-verification 2 of 3 — final (round history at the end)

## Verdict: ✅ PASS (round 3, `e5125ad`)

Every one of the 27 ACs is now pinned by a test of the code that decides it, the gate is green and the real run
meets the target. Both round-2 survivors are now caught: M19 by Hypothesis properties on `is_better`, M26 by a
check on the exact parity slice. One wiring residual is accepted and explained below. It is not an AC gap.

## Gate Check (round 3)

| Gate | Command | Result |
| ---- | ------- | ------ |
| Quick | `uv run poe check` | exit 0 — ruff, format and pyright clean (0 errors); **370 passed, 14 deselected** |
| Coverage | `uv run poe coverage` | **95.13 %** (floor 87 %) |
| Heavy | `uv run poe heavy` | **14 passed** (38.0 s) |

There are 384 tests (round 2: 382), so +2 and none removed. The author's reported numbers match.

## Re-check of TRN-04 and EXP-02 (spec unchanged since `bb9c676`)

| AC | Spec outcome | `file:line` — assertion | Result |
| -- | ------------ | ----------------------- | ------ |
| TRN-04 | best-validation epoch kept, **first on ties**; no test sample read through the port before export + parity | `tests/learning/test_training_values.py:115` `not is_better(a, a)` (tie keeps the earlier epoch); `:120` `is_better(c, b) == (c > b)`, antisymmetric; rule at `src/vultus/learning/domain/training.py:88`, used at `src/vultus/learning/adapters/torch/trainer.py:134`; `tests/learning/test_torch_trainer.py:69` best ≠ last, kept weights = best; ordering `tests/learning/test_use_cases.py:157` | ✅ PASS |
| EXP-02 | top-1 + 1e-4 on **the first** `min(256, |validation|)` samples | `test_use_cases.py:192`: 256 happy + 44 neutral, `np.array_equal(seen, materialise(validation).images[:256])` (`:207`); `predict:3` for 3 samples `:157`; tolerance/top-1 `:103`, `:107`, `:112` | ✅ PASS |

**Tally (round 3)**: 27 ACs: **27 PASS, 0 GAP**.

## Discrimination Sensor — round 3

Same safe copy/restore. `git status --short` was empty afterwards.

| # | File | Mutation | Killed by | Result |
| - | ---- | -------- | --------- | ------ |
| M19a | `domain/training.py:91` | `is_better`: `>` → `>=` | `test_training_values.py:115` | ✅ killed (fast) |
| M19b | `adapters/torch/trainer.py:134` | trainer skips `is_better` and inlines `accuracy >= best_accuracy` | — | ⚠️ survived (accepted residual) |
| M19c | `adapters/torch/trainer.py:134` | `is_better` arguments swapped | `test_torch_trainer.py:55` (no epoch ever kept → `TrainingSummary` refuses `best_epoch 0`) | ✅ killed (heavy) |
| M26 | `application/training.py:77` | parity on the last 256 | `test_use_cases.py:192` | ✅ killed (fast) |
| M26b | `application/training.py:77` | parity slice off by one (`[1:257]`) | `test_use_cases.py:157` | ✅ killed (fast) |

**Result**: 4 of 5 killed. Over all three rounds, 33 distinct mutants were injected and 32 are killed.

**Accepted residual (M19b)**. The tie rule lives in a tested pure function and the trainer calls it
(`trainer.py:134`, checked by reading the code). A future edit that bypasses it with an inline `>=` would go
unnoticed, because no torch fixture ties at the maximum. Pinning that would take a heavy fixture with a forced tie,
which costs more than the risk is worth. Recommended action: none. If the master wants it closed, inject the
selection rule into the trainer, or add a fast test that the trainer's module refers to `is_better`.

## Real Run (RUN-01) — still valid at `e5125ad`

The fix rounds' `src/` changes are behaviour-preserving extractions (`weighted_loss`, whose weight buffer moves to the
device with the module, and `is_better`, which is the same strict `>`) plus two CLI warnings. Re-run at HEAD, `vlts evaluate` still gives accuracy 0.8738 /
balanced 0.7786 / macro F1 0.7872, and the file hash is still `4ffd22b7…`.

| Check | Evidence | Result |
| ----- | -------- | ------ |
| Card hash = file hash | `4ffd22b74893bbcb8bed476f6fcb741d5b9396e9eaede879be747604ff61b987` both | ✅ |
| `vlts evaluate` reproduces the card | every metric and all 49 confusion cells equal | ✅ |
| ≥ 0.80 on FER+ test (3 137) | accuracy **0.8738** | ✅ |
| VRAM ≤ 6 GB | peak **2993 MiB** of 6141 (idle 1101) in `runs/vram.log` | ✅ |
| Best epoch | 44 (val 0.88293). Epoch 56 ties; the strict `>` kept the first | ✅ |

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

## Acceptance Criteria — full evidence (line numbers at `e5125ad`)

| AC | `file:line` — assertion | Result |
| -- | ----------------------- | ------ |
| LBL-01 | `tests/learning/test_ferplus_labels.py:42` known rows incl. tie/contempt/unknown/NF; `:49`, `:58`, `:66` properties | ✅ |
| DAT-01 | `test_ferplus_source.py:169` mismatch deletes and names `sub/file.bin`; `:189` failed download leaves nothing; `test_ferplus_real.py:26` real pins | ✅ |
| DAT-02 | `test_ferplus_source.py:175` present + right hash → opener never called; `:182` wrong hash re-downloads | ✅ |
| DAT-03 | `test_ferplus_source.py:73`, `:88` manifest counts; `test_ferplus_real.py:26` exact spec table; `test_cli_learning.py:44` printed counts | ✅ |
| DAT-04 | `test_ferplus_source.py:107`, `:118`, `:124`, `:130` | ✅ |
| DAT-05 | `test_datasets.py:179`; contract `TestNpzDataset` `:85` | ✅ |
| FLD-01..05 | `test_datasets.py:114`, `:129`, `:137`, `:149`, `:167` | ✅ |
| SPL-01 | `test_split.py:20`, `:29`, `:39` (half-up "round"), `:46` | ✅ |
| DSC-01 | `test_datasets.py:42-76` × InMemory / Npz / ImageFolder / Subset | ✅ |
| TRN-01 | `tests/test_architecture.py:148`; `test_cli_learning.py:29` (`[]` heavy modules after `--help`/`--version`) | ✅ |
| TRN-02 | `test_torch_trainer.py:55` `np.array_equal` of ONNX outputs | ✅ |
| TRN-03 | `test_split.py:77`, `:86`, `:93`; `test_torch_trainer.py:93` | ✅ |
| TRN-04 | `test_training_values.py:115`, `:120`; `test_torch_trainer.py:69`; `test_use_cases.py:157`, `:210` | ✅ |
| EXP-01 | `test_torch_trainer.py:82`, `:103`; `test_onnx_and_store.py:54` | ✅ |
| EXP-02 | `test_use_cases.py:103`, `:107`, `:112`, `:192`, `:210` | ✅ |
| EXP-03 | `test_model_card.py:52`, `:83`; `test_use_cases.py:171`; `test_torch_trainer.py:127` sha256 of the file | ✅ |
| EXP-04 | `test_model_card.py:148` | ✅ |
| EVL-01..02 | `test_metrics.py:21`, `:39`, `:54`, `:68` | ✅ |
| EVL-03 | `test_cli_learning.py:62`, `:79` | ✅ |
| EVL-04 | `test_use_cases.py:64`; `test_cli_learning.py:98` | ✅ |
| EVL-05 | `test_use_cases.py:171`; `test_cli_learning.py:135`, `:152` | ✅ |
| RUN-01 | real-run section above | ✅ |

## Rules & Code Quality (re-checked over `483c0bc..e5125ad`)

- Vendor SDKs appear only in `*/adapters/` and `cli/` (architecture guard green).
- No `Any`.
- No emotion/feeling/sentiment in the added lines.
- No data or weights tracked.
- No AI trailer in any commit message, `bb9c676` and `e5125ad` included.
- The fix round touched only the files its gaps needed. `weighted_loss` is a small, tested seam rather than a new
  abstraction.

---

## History — round 2 (`483c0bc..bb9c676`, recorded in `11f35d9`)

- **Verdict**: ⚠️ FAIL (minor).
- **Gate**: check exit 0, 368 passed. Coverage 95.12 %. Heavy 14/14.
- **ACs**: 25 PASS, 2 GAP.
- **Sensor**: 11 of 13 killed.
  - Fix round 1 killed all five round-1 survivors (M13, M15, M18, M20, M22), plus M15b, M23–M25, M27 and M28.
  - Survivors: M19 (tie rule `>` → `>=`; the fixture had no tie at the maximum, though the real run tied in epochs
    44 and 56) and M26 (parity on the last 256 instead of the first).
- **Spec amendments in `bb9c676`**: TRN-04 (first on ties; "read" means through the port), EXP-02
  (`min(256, |validation|)`), EVL-05 (warn without `--test-path`).

## History — round 1 (`483c0bc..398d1a3`, recorded in `dca8dc6`)

- **Verdict**: ❌ FAIL (test strength), with behaviour verified correct.
- **Gate**: check exit 0, 365 passed. Coverage 95.44 %. Heavy 10/10.
- **ACs**: 22 PASS, 5 GAP (DAT-04, TRN-03, TRN-04, EXP-01, EXP-02).
- **Sensor**: 17 of 22 killed.
  - Survivors: M13 (`PARITY_SAMPLES` → 1), M15 (`MIN_AGREEMENT` → 0.2), M18 (`/255` dropped from the graph), M20
    (last-epoch weights kept) and M22 (class weights dropped from the loss).
  - Root cause: the heavy torch fixture never learned. Validation accuracy was 0.1429 in all 3 epochs and every
    prediction was `neutral`, so the best-epoch and normalisation assertions were vacuous.
- **Spec-precision flags**:
  - TRN-04 "read": the `.npz` is opened up front.
  - EVL-05: a folder run without `--test-path` was silent.
  - EXP-02 with fewer than 256 validation samples.
  - `--device auto` fallback notice.
  - All four were resolved in `bb9c676` by spec amendments and CLI warnings.
- **Real run**: identical to the section above. Not retrained.
