# Evaluation Targets

## Primary: qwen25_05b_35pct

Tests whether Qwen2.5-0.5B compressed to the paper's ~35% setting preserves
downstream performance on the paper's seven benchmarks, with the paper's
protocol (zero-shot MMLU acc; HellaSwag, ARC-C, ARC-E, PIQA acc_norm;
WinoGrande acc; 5-shot GSM8K strict match).

- **Benefit metrics (scored):** `downstream_avg` (coefficient 1.0) and
  `downstream_retention_pct` (0.5), higher is better.
- **Constraint (pass/fail):** at most 311,449,472 parameters counted from the
  checkpoint's weights; standard `Qwen2ForCausalLM` (no custom code, no
  quantization config), finite weights and outputs, lossless tokenizer. A
  violation scores 0 on every scored metric. `param_count_m`,
  `pruning_ratio_pct`, `vocab_size` and `intermediate_size` record the
  structure (coefficient 0).
- **Diagnostics (coefficient 0):** the seven per-benchmark scores and
  `hard_task_avg` (MMLU and GSM8K).
- **Paper targets (`scoring/reference.json`):** COMPACT 35.3 avg / 70.4%
  retention; dense 50.2; ShortGPT 29.4; ACT^2 without vocabulary pruning 31.6.
- **Reproduced (hidden test):** COMPACT 35.31 / 70.44%; dense 50.13; ShortGPT
  (at the gym budget) 29.07; ACT^2 without vocabulary pruning 31.48.
- **How to run:** `scripts/method.sh` and `scripts/baseline.sh` build
  `submissions/*`; `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`
  (no arguments, one GPU) score every submission.
