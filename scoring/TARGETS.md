# Evaluation Targets

## Primary: qwen25_05b_35pct

Tests whether a compressed Qwen2.5-0.5B model preserves downstream
multiple-choice benchmark performance at the paper's high-compression
small-model setting.

- **Benefit metrics:** `downstream_avg` and `downstream_retention_pct` are
  higher-is-better.
- **Constraint metrics:** `param_count_m`, `pruning_ratio_pct`, `vocab_size`,
  and `intermediate_size` confirm that the submitted model actually matches the
  intended compression regime.
- **How to run:** evaluate the dense and compressed models on MMLU, HellaSwag,
  WinoGrande, ARC-Challenge, ARC-Easy, and PIQA, then compute the task average
  and retention against the dense reference.
