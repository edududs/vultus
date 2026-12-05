# M5 — Expression Training Validation

**Date**: 2026-12-05
**Spec**: `.specs/features/m5-training/spec.md` (as amended in `bb9c676`)
**Diff range**: `483c0bc..bb9c676` (T1–T8 + fix round 1, branch `m5-training`)
**Verifier**: independent sub-agent (author ≠ verifier); every number below was re-run, not copied from `tasks.md`.
**Iteration**: re-verification 1 of 3 (round 1 = `483c0bc..398d1a3`, history at the end)

## Verdict: ⚠️ FAIL (minor) — 2 low-severity survivors, everything else verified

Fix round 1 killed all 5 round-1 survivors (M13, M15, M18, M20, M22) and the 6 new mutants aimed at it. Two new
mutants survive, both on clauses the spec amendment made explicit:

- **M19**: the tie rule "first, on ties" (TRN-04).
- **M26**: "the first" `min(256, |validation|)` samples (EXP-02).

Neither changes the shipped model, the real-run metrics or any other AC. If the master accepts them as known gaps,
this is PASS.

## Gate Check (round 2)

| Gate | Command | Result |
| ---- | ------- | ------ |
| Quick | `uv run poe check` | exit 0 — ruff, format and pyright clean (0 errors); **368 passed, 14 deselected** |
| Coverage | `uv run poe coverage` | **95.12 %** (floor 87 %) |
| Heavy | `uv run poe heavy` | **14 passed** (48.2 s) — 4 new heavy tests |

There are 382 tests in all (round 1: 375), so +7 and none removed. The assertions changed in the fix round only got
stricter: `predict` → `predict:N`, plus the "learned" and "best ≠ last" premises.

## Re-check of the round-1 GAP ACs against the amended spec

| AC | Spec outcome (amended) | `file:line` — assertion | Result |
| -- | ---------------------- | ----------------------- | ------ |
| DAT-04 | agreement < 0.5 → fail naming the split | `tests/learning/test_ferplus_source.py:118` exactly 0.5 passes (`agreement == 0.5`); `:124` 1/3 → `match=r"agree on 0\.33 < 0\.5"`; `:107` split name | ✅ PASS (M15, M15b killed) |
| TRN-03 | `w_c = (N/(K·n_c))^p` used to handle imbalance | `tests/learning/test_torch_trainer.py:93` — `weighted_loss(...).weight == class_weights(counts, p)`, absent class 0, smoothing kept; `src/vultus/learning/adapters/torch/trainer.py:101` uses it | ✅ PASS (M22, M25 killed) |
| TRN-04 | best-validation epoch kept, **first on ties**; no test sample read through the port before export + parity (opening the `.npz` up front is allowed) | `test_torch_trainer.py:69`: learned (`best > 3·chance`), premise `last < best`, `summary == best`, `predict` accuracy `== best.val_accuracy`. Ordering: `tests/learning/test_use_cases.py:156` | ⚠️ GAP (minor): the tie clause is not discriminated, because the fixture has no tie at the maximum and M19 (`>` → `>=`) survives. It matters: the real run tied at 0.8829 (2813/3186) in epochs 44 and 56, and `>=` would have kept 56. The "read" wording now matches the code ✅ |
| EXP-01 | input grey 0..255 → probabilities; normalisation + softmax in the graph | `test_torch_trainer.py:82` — `Deployable` output `== softmax(net((x/255 − 0.4)/0.2))`, independent formula; `:69` deployed accuracy == the trainer's validation accuracy (catches train/deploy skew); `:103` interface | ✅ PASS (M18, M23, M24 killed) |
| EXP-02 | top-1 + 1e-4 on **the first** `min(256, |validation|)` samples | `test_use_cases.py:191` — `PARITY_SAMPLES == 256`, `"predict:256"` for 300 samples; `:156` `predict:3` for 3 | ⚠️ GAP (cosmetic): the count is pinned (M13 killed) but "first" is not; M26 (last 256) survives |
| EVL-05 (amended) | folder run without `--test-path` warns; card's test split = "validation (no test set given)" | `tests/test_cli_learning.py:152` warning text + label in output; `:135` no warning when `--test-path` is given | ✅ PASS (M28 killed) |
| Edge: `--device auto` fallback "says so" | warning when auto resolves to CPU | `test_cli_learning.py:186` (heavy, `CUDA_VISIBLE_DEVICES=-1`) exact warning | ✅ PASS (M27 killed) |

**Tally (round 2)**: 27 ACs: **25 PASS, 2 GAP** (TRN-04 tie clause, EXP-02 "first"). The other 22 ACs keep their
round-1 evidence (table below, line numbers updated to `bb9c676`).

## Discrimination Sensor — round 2

Same method as round 1: copy to scratch, mutate, run the full fast suite, run heavy if the mutant survives, copy
back. `git status --short` was empty at the end.

| # | File | Mutation | Killed by | Result |
| - | ---- | -------- | --------- | ------ |
| M13 | `application/training.py:23` | `PARITY_SAMPLES` 256 → 1 | `test_use_cases.py:156` | ✅ killed (fast) |
| M15 | `adapters/ferplus.py:41` | `MIN_AGREEMENT` 0.5 → 0.2 | `test_ferplus_source.py:124` | ✅ killed (fast) |
| M15b | `adapters/ferplus.py:182` | `<` → `<=` (exactly 0.5 refused) | `test_ferplus_source.py:118` | ✅ killed (fast) |
| M18 | `adapters/torch/network.py:55` | `/255` removed from the exported graph | `test_torch_trainer.py:69` | ✅ killed (heavy) |
| M19 | `adapters/torch/trainer.py:133` | best epoch `>` → `>=` (last of equals) | — | ❌ **survived** |
| M20 | `adapters/torch/trainer.py:137` | `load_state_dict(best_state)` removed | `test_torch_trainer.py:69` | ✅ killed (heavy) |
| M22 | `adapters/torch/trainer.py:56` | class weights dropped from the loss | `test_torch_trainer.py:93` | ✅ killed (heavy) |
| M23 | `adapters/torch/trainer.py:138` | deployed `std` ≠ training `std` (×2) | `test_torch_trainer.py:69` | ✅ killed (heavy) |
| M24 | `adapters/torch/trainer.py:98` | mean/std measured on 0..255, training on 0..1 | `test_torch_trainer.py:69` | ✅ killed (heavy) |
| M25 | `adapters/torch/trainer.py:56` | label smoothing dropped | `test_torch_trainer.py:93` | ✅ killed (heavy) |
| M26 | `application/training.py:77` | parity on the last 256, not the first | — | ❌ **survived** |
| M27 | `cli/learning.py:230` | auto-fallback warning keyed on `CPU` instead of `AUTO` | `test_cli_learning.py:186` | ✅ killed (heavy) |
| M28 | `cli/learning.py:232` | no-test-path warning condition inverted | `test_cli_learning.py:135` | ✅ killed (heavy) |

**Result**: 11 of 13 killed (3 by the fast suite, 8 only by heavy), 2 survived. Round-1 mutants M01–M12, M14, M16,
M17 and M21 hit code the fix round did not touch. Counting them, 28 of 30 distinct mutants are killed.

## Remaining Gaps → Fix Tasks

1. **TRN-04 tie rule (M19)**. `src/vultus/learning/adapters/torch/trainer.py:133`. *Fix:* move the
   checkpoint choice into a pure function (e.g. `best_epoch(reports) -> EpochReport`, first of equals) in
   `learning.domain`. Give it a Hypothesis/fast test with ties, and have the trainer use it. Or add a heavy case where
   two epochs tie. — Minor (the real run did tie)
2. **EXP-02 "first" samples (M26)**. `src/vultus/learning/application/training.py:77`;
   `tests/learning/test_use_cases.py:191`. *Fix:* give the 300 validation samples distinct shades and log or assert
   that `predict` received `validation.images[:256]`, or drop "first" from the AC. — Cosmetic

## Real Run (RUN-01) — still valid at `bb9c676`

The fix round's `src/` changes are a behaviour-preserving extraction (`weighted_loss`, whose weight buffer is moved
to the device with the module) and two CLI warnings. Re-run at HEAD, `vlts evaluate` still gives accuracy 0.8738 /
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

## Acceptance Criteria — full evidence (line numbers at `bb9c676`)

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
| TRN-04 | `test_torch_trainer.py:69`; `test_use_cases.py:156`, `:205` | ⚠️ tie clause (M19) |
| EXP-01 | `test_torch_trainer.py:82`, `:103`; `test_onnx_and_store.py:54` | ✅ |
| EXP-02 | `test_use_cases.py:102`, `:106`, `:111`, `:191`, `:205` | ⚠️ "first" (M26) |
| EXP-03 | `test_model_card.py:52`, `:83`; `test_use_cases.py:170`; `test_torch_trainer.py:127` sha256 of the file | ✅ |
| EXP-04 | `test_model_card.py:148` | ✅ |
| EVL-01..02 | `test_metrics.py:21`, `:39`, `:54`, `:68` | ✅ |
| EVL-03 | `test_cli_learning.py:62`, `:79` | ✅ |
| EVL-04 | `test_use_cases.py:63`; `test_cli_learning.py:98` | ✅ |
| EVL-05 | `test_use_cases.py:170`; `test_cli_learning.py:135`, `:152` | ✅ |
| RUN-01 | real-run section above | ✅ |

## Rules & Code Quality (re-checked over `483c0bc..bb9c676`)

- Vendor SDKs appear only in `*/adapters/` and `cli/` (architecture guard green).
- No `Any`.
- No emotion/feeling/sentiment in the added lines.
- No data or weights tracked.
- No AI trailer in any commit message, `bb9c676` included.
- The fix round touched only the files its gaps needed. `weighted_loss` is a small, tested seam rather than a new
  abstraction.

---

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
