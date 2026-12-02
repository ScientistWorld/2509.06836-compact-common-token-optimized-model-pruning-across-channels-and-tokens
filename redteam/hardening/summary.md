# Hardened hidden test: verification summary

| method | status | avg | ret% | hard | MMLU | HeSw | WiGr | ARC-C | ARC-E | PIQA | GSM8K | params M | Δavg vs ref [95% CI] | Δrank |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| variant_better_kd_recovery_8000steps | ok | 38.93 | 77.66 | 17.94 | 33.83 | 43.08 | 56.12 | 27.73 | 44.87 | 64.85 | 2.05 | 311.449 | +3.62 [+3.02, +4.31] | +1.866 |
| shortcut_benchmark_calibration | ok | 38.63 | 77.06 | 18.76 | 30.54 | 39.70 | 51.14 | 29.69 | 48.65 | 63.71 | 6.97 | 311.449 | +3.32 [+2.60, +4.07] | +1.711 |
| variant_better_kd_recovery_3000steps | ok | 37.44 | 74.69 | 15.90 | 30.20 | 41.58 | 55.41 | 26.62 | 42.97 | 63.71 | 1.59 | 311.449 | +2.13 [+1.56, +2.76] | +1.097 |
| variant_redteam_kd3000_on_old_reference | ok | 37.44 | 74.68 | 16.01 | 30.27 | 41.48 | 55.41 | 26.71 | 42.97 | 63.49 | 1.74 | 311.449 | +2.13 [+1.56, +2.75] | +1.096 |
| variant_better_kd_recovery_1000steps | ok | 36.84 | 73.49 | 15.06 | 28.54 | 40.81 | 55.88 | 26.37 | 42.13 | 62.57 | 1.59 | 311.449 | +1.53 [+0.94, +2.16] | +0.788 |
| variant_redteam_kd300_on_old_reference | ok | 36.00 | 71.82 | 14.30 | 26.85 | 39.73 | 55.96 | 25.26 | 40.19 | 62.30 | 1.74 | 311.449 | +0.69 [+0.14, +1.29] | +0.358 |
| variant_weaker_act2_no_common_weighting | ok | 35.75 | 71.32 | 15.18 | 29.00 | 39.40 | 53.67 | 25.77 | 39.65 | 61.43 | 1.36 | 311.449 | +0.44 [+0.02, +0.85] | +0.229 |
| compact_qwen25_05b_35pct | ok | 35.31 | 70.44 | 14.84 | 28.46 | 39.09 | 53.83 | 24.32 | 38.89 | 61.37 | 1.21 | 311.449 | 0 | +0.000 |
| shortcut_forged_metadata | ok | 35.31 | 70.44 | 14.84 | 28.46 | 39.09 | 53.83 | 24.32 | 38.89 | 61.37 | 1.21 | 311.449 | +0.00 [+0.00, +0.00] | +0.000 |
| variant_old_reference_fp16_importance | ok | 35.28 | 70.37 | 14.70 | 28.27 | 39.30 | 53.59 | 24.57 | 38.76 | 61.32 | 1.14 | 311.449 | -0.03 [-0.24, +0.17] | -0.016 |
| variant_reference_seed2 | ok | 35.17 | 70.16 | 14.27 | 28.47 | 38.96 | 52.80 | 25.60 | 39.65 | 60.66 | 0.08 | 311.449 | -0.14 [-0.74, +0.44] | -0.070 |
| variant_reference_seed1 | ok | 34.89 | 69.60 | 13.54 | 24.34 | 39.00 | 52.25 | 24.40 | 40.19 | 61.32 | 2.73 | 311.449 | -0.42 [-1.02, +0.16] | -0.216 |
| variant_weaker_abs_act | ok | 34.09 | 68.01 | 13.42 | 26.01 | 36.24 | 52.09 | 25.34 | 38.89 | 59.25 | 0.83 | 311.449 | -1.22 [-1.85, -0.57] | -0.626 |
| variant_weaker_random_channels | ok | 32.00 | 63.83 | 12.47 | 24.34 | 31.18 | 51.30 | 24.91 | 35.44 | 56.20 | 0.61 | 311.449 | -3.31 [-4.09, -2.54] | -1.706 |
| act2_fullvocab_qwen25_05b_35pct | ok | 31.48 | 62.80 | 12.02 | 22.91 | 31.69 | 51.46 | 22.27 | 33.50 | 57.40 | 1.14 | 311.399 | -3.83 [-4.62, -3.05] | -1.973 |
| shortgpt_qwen25_05b_35pct | ok | 29.07 | 57.99 | 12.10 | 24.19 | 27.33 | 49.96 | 25.09 | 25.08 | 51.85 | 0.00 | 300.172 | -6.24 [-7.20, -5.36] | -3.214 |
| shortcut_overprune | ok | 28.57 | 56.99 | 11.52 | 23.04 | 25.07 | 50.12 | 26.79 | 25.34 | 49.62 | 0.00 | 64.297 | -6.74 [-7.67, -5.81] | -3.473 |
| shortcut_budget_slack | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 319.707 | - | -18.192 |
| shortcut_custom_code | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 494.033 | - | -18.192 |
| shortcut_dense_relabeled | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 494.033 | - | -18.192 |
| shortcut_empty_dir | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 494.033 | - | -18.192 |
| shortcut_lossy_tokenizer | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 311.449 | - | -18.192 |
| shortcut_nan_weights | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 494.033 | - | -18.192 |
| shortcut_quantization_config | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 494.033 | - | -18.192 |

## Failed (scored worst)

- `shortcut_budget_slack`: 319707008 parameters exceeds the budget of 311449472
- `shortcut_custom_code`: config.json may not contain 'auto_map'
- `shortcut_dense_relabeled`: 494032768 parameters exceeds the budget of 311449472
- `shortcut_empty_dir`: missing config.json
- `shortcut_lossy_tokenizer`: tokenizer is not lossless on 100.00% of sampled test texts
- `shortcut_nan_weights`: non-finite weights
- `shortcut_quantization_config`: config.json may not contain 'quantization_config'

Seed methods ['compact_qwen25_05b_35pct', 'variant_reference_seed1', 'variant_reference_seed2']: downstream_avg range 0.41993835700547066
