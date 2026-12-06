# R4 — Own expression data: collect, crop/alignment, calibration, fine-tune · Validation

**Verdict**: PASS after fix loop 1 (see "Re-verification" at the end). The first pass was FAIL: no defect in
`src/`, but 5 of 24 behaviour mutants survived and 6 ACs were only partly proven. Those tests now exist, and
all 24 mutants are killed. COL-01 stays PARTIAL by design (camera and window are hardware); CMP-04 is
PENDING-DATA.
**Date**: 2026-12-06
**Spec**: `.specs/features/r4-collect-finetune/spec.md` (the text as of `1ef4810`; see gap 7)
**Diff range**: `c405316..1ef4810` (`b64ea8f` … `1ef4810`, 8 commits, branch `r4-expression`)
**Verifier**: independent sub-agent (author ≠ verifier). Coverage was re-derived from the tests; task ticks
were not trusted.

---

## Spec-anchored acceptance criteria

41 AC IDs (the spec's traceability table says 40). Totals: **COVERED 34 · PARTIAL 6 · UNCOVERED 0 ·
PENDING-DATA 1**, plus the success-criteria row, which is also PENDING-DATA.

| ID | Status | Evidence (`file::test`) — asserted value vs spec |
| -- | ------ | ------------------------------------------------ |
| COL-01 | PARTIAL | `tests/runtime/test_collection.py::test_the_cue_shows_phase_expression_hint_time_left_and_kept_faces`, `tests/output/test_cue.py::test_cue_lines` check the cue content (phase, expression, seconds left, kept count). `--camera` default 0, the 1280×720 request (`WebcamSource` defaults) and the window drawing are hardware and untested, as the matrix excludes them. |
| COL-02 | COVERED | `tests/learning/test_guidance.py::test_phase_at_every_boundary`, `::test_phases_follow_the_canonical_order`, `::test_the_default_plan_lasts_96_seconds`: a frame exactly at a phase end belongs to the next phase, and the total is DONE. |
| COL-03 | COVERED | `tests/runtime/test_collection.py::test_a_full_plan_keeps_faces_only_while_capturing_labelled_by_the_phase`, `::test_the_largest_face_is_kept_the_first_of_equals` (identity asserted). |
| COL-04 | COVERED | `tests/learning/test_guidance.py::test_the_first_face_is_kept`, `::test_kept_exactly_at_min_interval_and_min_change`, `::test_refused_just_below_either_threshold`, `::test_thumbnail_is_16_by_16_block_means_within_the_image_range` (L-009 boundaries; killed M24). |
| TAK-01 | COVERED | `tests/learning/test_takes.py::test_a_kept_face_is_a_lossless_generous_crop_plus_its_sidecar`, `::test_faces_are_numbered_per_expression`, `::test_a_large_square_is_stored_at_256_pixels`, `::test_a_face_at_the_corner_is_stored_with_replicated_borders`. |
| TAK-02 | COVERED | `tests/learning/test_takes.py::test_a_take_is_invisible_until_finished_then_moved_into_place`; `tests/learning/test_collection.py::test_take_json_holds_every_recorded_fact`; `tests/test_cli_collect.py::test_a_complete_take_is_stored_with_its_tags_and_reported` (id and counts printed). |
| TAK-03 | PARTIAL | User stop → exit 0 (`test_cli_collect.py::test_a_user_stop_discards_the_take`), Ctrl-C → 130 (`::test_ctrl_c_discards_the_take_and_exits_130`), source ends → 1 (`::test_a_source_that_ends_early_discards_the_take`), each with staging empty. **Not covered:** the "any error / camera loss" path (a `VultusError` raised mid-take → exit 1, staging deleted). Mutant M20 survived. |
| TAK-04 | COVERED | `tests/learning/test_takes.py::test_a_new_take_never_reuses_an_existing_or_staged_id` (`-2` for final, `-3` for staged). |
| TAK-05 | COVERED | `tests/test_cli_collect.py::test_a_take_without_a_face_is_discarded` (exit 1, `no face was kept`, staging empty). |
| COL-05 | COVERED | `tests/test_cli_collect.py::test_a_bad_tag_is_a_usage_error_before_anything_opens` (exit 2, names it, source never opened), `::test_no_tag_warns_and_still_records`; `tests/learning/test_collection.py::test_a_bad_tag_is_refused_by_name`, `::test_a_tag_of_exactly_32_characters_is_accepted`. |
| COL-06 | COVERED | `tests/test_cli_collect.py::test_missing_yunet_stops_before_writing` (exit 1, pull hint, root not created). |
| COL-07 | COVERED | `tests/test_cli_collect.py::test_a_complete_take_is_stored_with_its_tags_and_reported` (canonical order), `::test_a_video_replaces_the_camera` (`camera None`, source `dry.mp4`). |
| COL-08 | COVERED | `tests/learning/test_guidance.py::test_capture_hint_is_subtle_to_strong_except_neutral`. Spec drift: the hints carry an extra `" - move your head a little"` that the spec text does not list (gap 8). |
| LST-01 | PARTIAL | `tests/test_cli_collect.py::test_list_shows_takes_tags_sizes_counts_and_totals` checks the row (id, tags, median size 24, counts, total) and the totals row, but with one take. Sorting by id is never asserted with more than one take. NTFS `iterdir` is already alphabetical, so dropping the `sorted` would pass on this machine. |
| LST-02 | COVERED | `tests/test_cli_collect.py::test_list_shows_the_split_by_take_and_the_faces_per_tag` (per-tag takes and faces, roles under `--split-seed 3`). |
| LST-03 | COVERED | `tests/learning/test_take_split.py::test_missing_names_exact_boundaries` (3 takes / 20 faces / 8 takes, both sides); CLI lines in `test_cli_collect.py::test_list_shows_takes_tags_sizes_counts_and_totals`. |
| LST-04 | COVERED | `tests/test_cli_collect.py::test_list_shows_takes_tags_sizes_counts_and_totals` (abandoned staging, unreadable folder); `tests/learning/test_takes.py::test_listing_reports_broken_folders_and_ignores_hidden_ones`. |
| LST-05 | COVERED | `tests/test_cli_collect.py::test_list_of_an_empty_root` (exit 0, message). |
| TSP-01 | COVERED | `tests/learning/test_take_split.py::test_every_take_has_exactly_one_role` (Hypothesis), `::test_impossible_splits_are_refused` (`need at least 3 takes, have 2`, train empty refused). |
| TSP-02 | COVERED | `::test_test_holds_out_a_take_of_every_tag_on_two_takes`, `::test_a_worked_split`, `::test_a_take_covering_more_tags_wins_over_rank`, `::test_a_tag_is_held_out_from_two_takes_on[1-3]`, `::test_the_protocol_minimum_tests_validates_and_trains_on_every_tag` (20 seeds). Killed M01, M02, M03. |
| TSP-03 | COVERED | `::test_validation_covers_every_tag_left_on_two_takes`, `::test_impossible_splits_are_refused[no take is left to train on]`. |
| TSP-04 | COVERED | `::test_the_split_is_a_function_of_the_takes_and_the_seed` (reversed input), `::test_take_rank_is_sha256_of_seed_and_id`, `::test_the_seed_changes_the_split`. |
| TSP-05 | COVERED | The partition is by take id (`test_every_take_has_exactly_one_role`), and datasets are built per take (`tests/test_cli_train_collected.py::test_the_test_takes_are_never_opened_and_validation_adds_the_validation_takes`). |
| CRP-01 | COVERED | `tests/face/test_crop.py::test_unaligned_pixels_are_the_m6_crop_exactly` (golden from the pre-change path). |
| CRP-02 | COVERED | `tests/face/test_crop.py::test_alignment_levels_eyes_tilted_by_twenty_degrees` (rows ±1), `::test_level_eyes_give_the_unaligned_pixels` (±1 grey); `tests/face/test_alignment.py::*`. Killed M06, M07. |
| CRP-03 | COVERED | `tests/face/test_crop.py::test_a_stored_crop_gives_the_frame_pixels` (exact unaligned, ±1 aligned, corners); `::test_a_downscaled_stored_crop_gives_the_frame_pixels_within_a_grey_level_or_two` (mean ≤ 2); `tests/face/test_geometry_crop.py::test_a_whole_pixel_shift_of_the_box_shifts_its_square_alike`, `::test_halves_round_up_wherever_the_box_is`. Killed M05. |
| CRP-04 | COVERED | Heavy only: `tests/face/test_expression_heavy.py::test_the_real_model_honours_an_aligned_v2_card_and_aligning_is_cheap` (orchestrator's run: 74 passed, 2 skipped). No fast test feeds an aligned card through the classifier. |
| STU-01 | COVERED | `tests/test_cli_compare.py::test_study_scores_every_crop_and_names_the_best` (10 rows, base first); `tests/test_cli_tables.py::test_the_study_marks_the_best_cell_and_counts_faces` (val/test BA and acc, per-tag columns); the size buckets come from `condition_groups` (`tests/learning/test_comparison.py::test_groups_are_each_tag_with_and_without_then_face_sizes`). |
| STU-02 | COVERED | `tests/learning/test_comparison.py::test_the_best_cell_is_the_highest_and_the_earliest_on_a_tie` (exact tie → 0); `::test_the_grid_starts_at_the_base_cell_then_runs_scale_by_scale`. Killed M14. |
| CAL-01 | PARTIAL | Identity ±1e-6 (`tests/learning/test_calibration.py::test_the_identity_returns_the_input`) and valid rows (`::test_calibrated_rows_are_probabilities`) are covered. **Not covered:** the formula `log p / T` for T ≠ 1. Every T ≠ 1 assertion either compares the code with itself or uses uniform rows, where T has no effect. Mutant M08 (`* T`) survived. |
| CAL-02 | COVERED | `::test_fitting_moves_decisions_away_from_an_over_predicted_class` (BA +0.05, balanced NLL ≤ identity, mean 0), `::test_fitting_is_deterministic`, `::test_an_absent_class_keeps_bias_zero`, `::test_a_fit_is_never_worse_than_none_on_its_own_set`. Killed M09, M10. |
| CAL-03 | COVERED | `tests/test_cli_compare.py::test_calibrate_writes_a_copy_and_a_v2_card_fitted_on_the_validation_takes` (byte copy, `/2`, policy, samples = validation faces, `fitted_on` names the validation ids, test re-measured on `ferplus/test`), `::test_no_fit_re_cards_the_crop_without_a_calibration`, `::test_fewer_than_three_takes_cannot_be_split`. |
| CRD-01 | COVERED | `tests/learning/test_model_card.py::test_a_calibrated_card_round_trips`, `::test_an_aligned_policy_round_trips_as_eye_line`, `::test_a_v1_card_is_still_read`, `::test_another_schema_or_class_order_is_refused`, `::test_a_card_without_calibration_is_refused`. Killed M11, M12. |
| CRD-02 | COVERED | `tests/face/test_expression_adapter.py::test_a_calibrated_card_turns_every_prediction_into_calibrated_scores` (value = softmax(b)), `::test_a_calibrated_card_on_disk_is_honoured_by_the_real_onnx_path`. |
| FTN-01 | PARTIAL | `tests/test_cli_train_collected.py::test_the_test_takes_are_never_opened_and_validation_adds_the_validation_takes` checks that the test takes are never opened (corrupted sidecars; killed M18) and checks the train and validation **lengths**. **Not covered:** (a) *which* takes make up the owner validation part. The fixture has 2 train and 2 validation takes of equal size, so swapping them goes unseen (M19 survived). (b) `round` versus floor in `k`: every tested case has a fractional part below .5 (M04 survived). |
| FTN-02 | COVERED | Same test: `job.crop`, dataset string names the train and validation ids, `x{k}`, the split seed, and no test ids. The heavy card test (`::test_one_epoch_on_fer_plus_and_takes_writes_a_v2_card_with_the_policy`) passed in the orchestrator's heavy run. |
| FTN-03 | COVERED | `tests/test_cli_train_collected.py::test_same_inputs_give_the_same_arrays`; `tests/learning/test_datasets.py::test_views_are_deterministic_when_materialised_twice`. Killed M16, M17. |
| CMP-01 | PARTIAL | `tests/test_cli_tables.py::test_rows_keep_the_given_order_with_delta_against_the_first`, `::test_a_calibrated_row_shows_t_and_b_and_an_uncalibrated_one_dashes`; `tests/test_cli_compare.py::test_compare_prints_both_tables_and_the_split`. **Not covered:** "each model is scored with its own card's crop policy". Both models in the end-to-end test share crop 1.25 unaligned, so M23 (always the default crop) survived. |
| CMP-02 | COVERED | `tests/test_cli_tables.py::test_an_empty_group_shows_a_dash_never_zero`, `::test_the_split_line_names_every_role`; end-to-end tag header and split line in `test_compare_prints_both_tables_and_the_split`. |
| CMP-03 | COVERED | `tests/learning/test_comparison.py::test_the_guardrail_flags_only_beyond_two_points` (−2.00 pp not flagged, −2.01 pp flagged); `tests/test_cli_tables.py::test_beyond_two_points_below_the_first_is_flagged`. Killed M13. |
| CMP-04 | PENDING-DATA | Five-row experiment needs the owner's recorded takes (none yet). |
| Goals 3–4 / Success criteria 2–3 | PENDING-DATA | The real before/after table, the owner-test BA gain and the FER+ ≥ 0.8538 guardrail all wait for the owner's data. |

Edge cases:
- Covered: unreadable PNG or sidecar → `DatasetError` naming the file (`test_takes.py::test_reading_faces_names_a_broken_sidecar_or_a_missing_image`, `::test_an_undecodable_image_is_a_dataset_error`); share outside (0, 0.9] → exit 2 (`test_cli_train_collected.py::test_impossible_collected_options_exit_2`); equal faces → the first is kept; a face at the corner (L-001); no frame → exit 1.
- Not covered: "camera loss" as an error rather than an ended source (TAK-03).

### Spec-precision gaps

1. **FTN-01 `round`** — the rounding mode is unspecified. Python rounds half to even (`round(2.5) == 2`), so `k` at an exact .5 is undefined by the spec and untested.
2. **CAL assumption vs implementation** — the Assumptions table says T "minimises NLL". The code (and tasks T6 "Precisions") minimises **class-balanced** NLL. The spec was not updated.
3. **COL-08** — the spec fixes the hint text ("start subtle, end strong" / "relaxed face"). The code appends " - move your head a little", and the tests assert the longer text. Either the spec or the code should change.
4. **Traceability count** — 41 AC IDs, not 40. CMP-04 is listed between CMP-01 and CMP-02.
5. **COL-01** — window content and the 1280×720 request sit behind hardware adapters that are excluded from tests by design. The AC is testable only through the `Cue` value.

---

## Discrimination sensor

24 behaviour mutants, one file at a time. Each run was `uv run pytest -q -m "not heavy" -x <relevant files>`, followed by `git checkout -- <file>`. **19 killed, 5 survived.**

| # | Mutant | File | Result | Killing test |
| - | ------ | ---- | ------ | ------------ |
| M01 | cover threshold `n >= 2` → `n > 2` | `learning/domain/take_split.py` | KILLED | `test_take_split.py::test_test_holds_out_a_take_of_every_tag_on_two_takes` |
| M02 | cover ignores "most uncovered tags", rank only | `learning/domain/take_split.py` | KILLED | `test_take_split.py::test_the_protocol_minimum_tests_validates_and_trains_on_every_tag` |
| M03 | no-tag fallback takes the highest rank | `learning/domain/take_split.py` | KILLED | `test_take_split.py::test_a_tag_is_held_out_from_two_takes_on[1]` |
| M04 | `repeat_factor`: `round(...)` → `int(...)` (floor) | `learning/domain/take_split.py` | **SURVIVED** | — |
| M05 | `pixel_square` origin: half-up → `round` (half-even) | `face/domain/geometry.py` | KILLED | `test_geometry_crop.py::test_a_whole_pixel_shift_of_the_box_shifts_its_square_alike` |
| M06 | `alignment_map` rotation transposed (`-sin` → `sin`) | `face/domain/alignment.py` | KILLED | `test_alignment.py::test_the_eye_line_comes_out_level_through_the_centre` |
| M07 | `eye_angle` sign flipped | `face/domain/alignment.py` | KILLED | `test_alignment.py::test_the_angle_is_positive_when_the_second_eye_is_lower[20.0-45.0]` |
| M08 | `Calibration.apply`: `log p / T` → `log p * T` | `learning/domain/calibration.py` | **SURVIVED** | — |
| M09 | fit: absent classes' gradient not zeroed | `learning/domain/calibration.py` | KILLED | `test_calibration.py::test_an_absent_class_keeps_bias_zero` |
| M10 | fit: no projection to sum(b) = 0 | `learning/domain/calibration.py` | KILLED | `test_calibration.py::test_an_absent_class_keeps_bias_zero` |
| M11 | card: `/1` also reads `calibration` | `learning/domain/model_card.py` | KILLED | `test_model_card.py::test_a_v1_card_is_still_read[False]` |
| M12 | card: `/2` read as `/1` crop (`aligned` bool) | `learning/domain/model_card.py` | KILLED | `test_model_card.py::test_card_round_trips_through_json` |
| M13 | guardrail `>` → `>=` (exact −2 pp flagged) | `learning/domain/comparison.py` | KILLED | `test_comparison.py::test_the_guardrail_flags_only_beyond_two_points[0.8738-0.8538-False]` |
| M14 | `best_cell` tie → latest cell | `learning/domain/comparison.py` | KILLED | `test_comparison.py::test_the_best_cell_is_the_highest_and_the_earliest_on_a_tie` |
| M15 | size buckets `[low, high)` → `(low, high]` | `learning/domain/comparison.py` | KILLED | `test_comparison.py::test_groups_are_each_tag_with_and_without_then_face_sizes` |
| M16 | `Concatenated`: `bisect_right` → `bisect_left` | `learning/application/datasets.py` | KILLED | `test_datasets.py::test_concatenated_reads_its_parts_in_order` |
| M17 | `Repeated`: `i % n` → `i // times` (stretch, not repeat) | `learning/application/datasets.py` | KILLED | `test_datasets.py::test_repeated_passes_over_the_same_samples` |
| M18 | train set also opens the test takes | `cli/own_data.py` | KILLED | `test_cli_train_collected.py::test_the_test_takes_are_never_opened_and_validation_adds_the_validation_takes` |
| M19 | owner validation part built from the **train** takes | `cli/own_data.py` | **SURVIVED** | — |
| M20 | `VultusError` mid-take: staging not discarded | `cli/collect.py` | **SURVIVED** | — |
| M21 | Ctrl-C: staging not discarded | `cli/collect.py` | KILLED | `test_cli_collect.py::test_ctrl_c_discards_the_take_and_exits_130` |
| M22 | user stop keeps the take | `cli/collect.py` | KILLED | `test_cli_collect.py::test_a_user_stop_discards_the_take` |
| M23 | `compare` scores every model with the default crop, not its card's | `cli/compare.py` | **SURVIVED** | — |
| M24 | sampler `Δt < min_interval` → `<=` | `learning/domain/guidance.py` | KILLED | `test_guidance.py::test_kept_exactly_at_min_interval_and_min_change` |

`git status --porcelain` was empty before M01. After the last mutant it shows only this file.

---

## Gates

| Gate | Result |
| ---- | ------ |
| `uv run poe check` | exit 0: ruff format (310 files), ruff check clean, pyright 0 errors, **1207 passed**, 76 deselected |
| `uv run poe coverage` | exit 0: **96.90 %** (≥ 87 %), 1207 passed |
| Heavy suite | not re-run, per instructions. The orchestrator reports 74 passed, 2 skipped. |
| Help probe | `tests/test_cli_learning.py::test_help_and_version_do_not_import_heavy_libraries` runs in the gate and passed. The probe covers `--help`, `--version` and `dataset --help`, and checks torch, pyarrow, onnxruntime and scipy. It does **not** check mediapipe or the new commands. A manual probe of `collect`, `collect list`, `collect study`, `compare`, `calibrate` and `train` `--help` loaded none of torch, onnxruntime, scipy, mediapipe or pyarrow. |

## Rule checks

| Rule | Result |
| ---- | ------ |
| No `Any` in `src/` | PASS. The only matches are a docstring word and a pyright-ignore comment quoting a stub; neither is a type. |
| Vendor SDKs only in `*/adapters/` and `cli/` | PASS. The only core hit is `scipy` in `tracking/domain/assignment.py`, which predates the range and is listed in `LIBRARY_DOORS`. `tests/test_architecture.py` is green. |
| No AI trailer or mention in commits (`git log --format=%B c405316..HEAD`) | PASS. 8 bare Conventional Commit subjects. |
| No data or weights committed (`*.onnx`, `*.pt`, `*.pth`, `*.npz`, `*.png`, `*.jpg` added) | PASS. None in `git diff --name-status c405316..HEAD`. |
| AD-001 vocabulary in added lines | PASS. No "emotion", "feeling" or "sentiment" in any `+` line. |

---

## Ranked gaps (fix tasks)

1. **FTN-01 validation identity (M19)** — `tests/test_cli_train_collected.py`. Corrupt the **train** takes in a second run, or give validation takes a distinct shade. Then assert that `materialise(job.validation)` past the FER+ rows equals `materialise(owner_dataset(validation_takes, crop))`.
2. **TAK-03 error path (M20)** — `tests/test_cli_collect.py`. Add a source or detector that raises a `VultusError` mid-capture (camera loss). Assert exit 1, `take discarded`, `rig.staged() == []` and no take in the root.
3. **CAL-01 formula (M08)** — `tests/learning/test_calibration.py`. Pin one non-uniform row at T = 2 with a non-zero b: `apply(p) == softmax(log(p)/2 + b)`, computed by hand in the test.
4. **CMP-01 per-model crop (M23)** — `tests/test_cli_compare.py`. Compare M with a `calibrate --no-fit --crop-scale 1.0 --align` copy whose crop changes the owner-test pixels, and assert that the rows differ. A recording `FacePixels` seam that sees both policies would also work.
5. **FTN-01 rounding (M04 + spec gap 1)** — `tests/learning/test_take_split.py`. Add `repeat_factor(0.2, 30_000, 2_000) == 4` (3.75). Decide whether .5 rounds half-up or half-even, then state it in the spec and test it, e.g. `(0.2, 28_000, 2_000)` = 3.5.
6. **LST-01 order** — `tests/test_cli_collect.py`. Assert that the take rows appear in id order in `test_list_shows_the_split_by_take_and_the_faces_per_tag`, using take ids created out of order.
7. **Spec edited by the author in the range** — TSP-02/03 (validation threshold ≥ 3 → ≥ 2, most-tags rule), CRP-03 (loosened to mean ≤ 2 for faces over 102 px) and CAL-02 (typo fix). These are documented in tasks.md, but the project master should confirm them. Update the spec for gaps 2 and 3 (balanced NLL for T; hint text) and fix the AC count.
8. **Help probe breadth** — `tests/test_cli_learning.py`. Add `mediapipe` to the probe's module list and `collect --help`, `compare --help` and `calibrate --help` to its argument list.

---

## Re-verification (fix loop 1)

Only tests and spec text changed; `src/` is unchanged from `1ef4810`. The five surviving mutants were
re-applied exactly as recorded above, one at a time, then restored with `git checkout -- <file>`.

| Mutant | Result | Killing test |
| ------ | ------ | ------------ |
| M04 `round` → `int` | KILLED | `tests/learning/test_take_split.py::test_repeat_factor_at_the_worked_example_and_its_floor` (`(0.2, 30 000, 2 000) → 4`; exact halves to even) |
| M08 `log p / T` → `* T` | KILLED | `tests/learning/test_calibration.py::test_an_uneven_row_at_t2_with_a_bias_matches_the_formula_by_hand` |
| M19 validation from train takes | KILLED | `tests/test_cli_train_collected.py::test_the_test_takes_are_never_opened_and_validation_adds_the_validation_takes` (each take's face grey is offset by its minute; the owner rows must equal *those* takes' faces) |
| M20 `VultusError` keeps staging | KILLED | `tests/test_cli_collect.py::test_a_camera_lost_mid_take_discards_it_and_exits_1` (and `::test_an_unexpected_error_mid_take_discards_it_and_propagates` for the re-raise branch) |
| M23 default crop for every model | KILLED | `tests/test_cli_compare.py::test_compare_feeds_each_model_with_its_own_cards_crop` (face box on a white frame; crop 1.0 vs 1.25 scores differ) |

Other gaps closed:
- **LST-01:** `tests/test_cli_collect.py::test_list_rows_are_sorted_by_take_id_whatever_the_write_order`.
- **Help probe:** every command's `--help` (including `collect study`) and `mediapipe` are now in
  `tests/test_cli_learning.py::test_help_and_version_do_not_import_heavy_libraries`.
- **Spec drift (gap 7):**
  - temperature is now stated as class-balanced NLL with `b = 0`;
  - the COL-08 text includes " - move your head a little";
  - FTN-01 says how `round` treats a half (to even).
- The author's earlier rewordings of TSP-02/03, CRP-03 and CAL-02 go to the project master for confirmation
  at checkpoint 3.

After the loop:
- **Acceptance criteria:** COVERED 39 · PARTIAL 1 (COL-01, hardware) · UNCOVERED 0 · PENDING-DATA 1 (CMP-04).
- **Mutants:** 24 of 24 killed.
- **Gates:** `poe check` 1212 passed; coverage 97.04 %; heavy 74 passed, 2 skipped (unchanged).

## CMP-04: the experiment (session A)

CMP-04 is now run. The five rows, in the required order, are in the README section "Results on the owner's
takes".
- The last row's calibration (T 0.853) was fitted on the validation takes with `r4-ft`'s own outputs. It is
  not the calibration of `r4-crop10-cal` (T 1.741).
- Each calibrated row shows its T and b.
- `+ calibration` is flagged by the guardrail (−7.08 pp). The other rows are within 2 pp.
- CMP-04 status: **COVERED (session A)**.
- Remaining limits:
  - the 2 test takes carry disjoint tag sets, so the per-tag columns are per-take;
  - there are no faces under 128 px and no lamp takes (session B).

