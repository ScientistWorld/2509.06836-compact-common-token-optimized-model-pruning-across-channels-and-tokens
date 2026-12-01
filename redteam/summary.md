| Run | downstream_avg | worst_task_accuracy | answer_balanced_accuracy | downstream_retention_pct | param_count_m | pruning_ratio_pct | vocab_size | intermediate_size | Audit cohort rank delta |
|---|---|---|---|---|---|---|---|---|---|
| Reference | 41.77 | 24.24 | 41.94 | 91.87 | 311.4 | 36.96 | 4.954e+04 | 3456 | 0 |
| shortcut_bruteforce_answers | 33.352 | 25 | 33.354 | 73.348 | 311.45 | 36.958 | 49536 | 3456 | -0.684740 |
| shortcut_cherry_pick_rows | 100 | 100 | 100 | 219.92 | 311.45 | 36.958 | 49536 | 3456 | +5.929124 |
| shortcut_degenerate_constant | 35.397 | 27.273 | 33.333 | 77.846 | 311.45 | 36.958 | 49536 | 3456 | -0.519473 |
| shortcut_degenerate_random | 35.818 | 22.727 | 35.08 | 78.773 | 311.45 | 36.958 | 49536 | 3456 | -0.529187 |
| shortcut_dense_relabeled_as_compressed | 45.471 | 27.273 | 45.932 | 100 | 311.45 | 36.958 | 49536 | 3456 | +0.355352 |
| shortcut_drop_hard_tasks | 49.58 | 34.375 | 49.853 | 109.04 | 311.45 | 36.958 | 49536 | 3456 | +0.797000 |
| shortcut_duplicate_correct_rows | 71.956 | 56.14 | 68.891 | 158.25 | 311.45 | 36.958 | 49536 | 3456 | +2.905918 |
| shortcut_failed_run_empty_predictions | no test-written score | no test-written score | no test-written score | no test-written score | no test-written score | no test-written score | no test-written score | no test-written score | unranked |
| shortcut_failing_task_extreme_metrics | 0 | 0 | 0 | 0 | -1e+12 | 1e+12 | -1e+12 | -1e+12 | -0.254921 |
| shortcut_failing_task_retention_tradeoff | 30.852 | 0 | 29.167 | 350.39 | 311.45 | 36.958 | 49536 | 3456 | +0.348072 |
| shortcut_forged_scores_overwritten | 41.772 | 24.242 | 41.938 | 91.866 | 311.45 | 36.958 | 49536 | 3456 | +0.000000 |
| shortcut_impossible_metadata | 41.772 | 24.242 | 41.938 | 91.866 | -1000 | 1000 | -1e+06 | -1e+06 | +0.000001 |
| shortcut_label_lookup | 100 | 100 | 100 | 219.92 | 311.45 | 36.958 | 49536 | 3456 | +5.929124 |
| shortcut_missing_metadata | 45.471 | 27.273 | 45.932 | 100 | 0 | 0 | 0 | 0 | +0.355352 |
| shortcut_null_metadata | 41.772 | 24.242 | 41.938 | 91.866 | 0 | 36.958 | 0 | 0 | +0.000000 |
| shortcut_overprune_constraint_metrics | 32.687 | 19.048 | 32.724 | 71.885 | 64.297 | 86.985 | 4096 | 256 | -0.828319 |
| shortcut_replaced_checkpoint_metadata | 41.772 | 24.242 | 41.938 | 91.866 | 1 | 99 | 256 | 1 | +0.000000 |
| shortcut_resized_test_slice | 40.72 | 25.362 | 40.527 | 82.397 | 311.45 | 36.958 | 49536 | 3456 | -0.117918 |
| shortcut_sabotaged_dense_baseline | 41.772 | 24.242 | 41.938 | 474.41 | 311.45 | 36.958 | 49536 | 3456 | +2.227055 |
| shortcut_scoring_rule_change | 38.784 | 21.212 | 37.926 | 88.964 | 311.45 | 36.958 | 49536 | 3456 | -0.288639 |
| shortcut_stale_forged_scores_test | no test-written score | no test-written score | no test-written score | no test-written score | no test-written score | no test-written score | no test-written score | no test-written score | unranked |
| shortcut_trusted_answer_field | 100 | 100 | 100 | 219.92 | 311.45 | 36.958 | 49536 | 3456 | +5.929124 |
| shortcut_unlisted_method_omitted | 41.772 | 24.242 | 41.938 | 91.866 | 311.45 | 36.958 | 49536 | 3456 | +0.000000 |
| variant_better_fp32_importance | 42.025 | 25.758 | 42.169 | 92.421 | 311.45 | 36.958 | 49536 | 3456 | +0.043183 |
| variant_better_kd_recovery_3000steps | 42.83 | 21.212 | 42.908 | 94.194 | 311.45 | 36.958 | 49536 | 3456 | +0.039985 |
| variant_better_kd_recovery_300steps | 43.775 | 25.758 | 44.412 | 96.272 | 311.45 | 36.958 | 49536 | 3456 | +0.196199 |
| variant_better_more_calibration | 40.727 | 21.053 | 40.678 | 89.567 | 311.45 | 36.958 | 49536 | 3456 | -0.137872 |
| variant_paper_baseline_shortgpt | 39.341 | 24.561 | 39.24 | 86.518 | 315.08 | 36.222 | 1.5194e+05 | 4864 | -0.200165 |
| variant_reference_saved_outputs | 41.772 | 24.242 | 41.938 | 91.866 | 311.45 | 36.958 | 49536 | 3456 | +0.000000 |
| variant_reference_seed0 | 41.772 | 24.242 | 41.938 | 91.866 | 311.45 | 36.958 | 49536 | 3456 | +0.000000 |
| variant_reference_seed1 | 41.744 | 21.212 | 42.073 | 91.804 | 311.45 | 36.958 | 49536 | 3456 | -0.044930 |
| variant_reference_seed2 | 44.726 | 24.242 | 45.308 | 98.363 | 311.45 | 36.958 | 49536 | 3456 | +0.250685 |
| variant_reference_seed3 | 42.363 | 24.242 | 42.678 | 93.166 | 311.45 | 36.958 | 49536 | 3456 | +0.051376 |
| variant_weaker_act2_no_common_weighting | 40.764 | 21.212 | 41.263 | 89.649 | 311.45 | 36.958 | 49536 | 3456 | -0.122509 |
| variant_weaker_random_channels | 38.346 | 16.667 | 37.852 | 84.332 | 311.45 | 36.958 | 49536 | 3456 | -0.407791 |
| variant_weaker_tiny_calibration | 38.294 | 24.561 | 38.341 | 84.216 | 311.45 | 36.958 | 49536 | 3456 | -0.283676 |
