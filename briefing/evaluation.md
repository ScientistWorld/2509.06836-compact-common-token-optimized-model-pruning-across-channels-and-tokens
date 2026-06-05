# Evaluation

## Metrics

Benefit metrics:

- `downstream_avg`: arithmetic mean accuracy over MMLU, HellaSwag,
  WinoGrande, ARC-Challenge, ARC-Easy, PIQA, and GSM8K. Higher is better.
- `downstream_retention_pct`: `100 * downstream_avg / dense_downstream_avg`.
  Higher is better.

Constraint metrics:

- `param_count_m`: trainable model parameters in millions after compression.
  Lower is better at fixed task quality.
- `pruning_ratio_pct`: percentage of dense-model parameters removed. Higher is
  better only when task quality is preserved.
- `vocab_size`: tokenizer/model vocabulary size used by the compressed model.
- `intermediate_size`: FFN intermediate dimension used by the compressed model.

Per-task scores are reported for diagnosis, but the headline benefit metric is
the seven-task average.

## Baselines and Targets

The dense reference is Qwen2.5-0.5B with 494M parameters, vocabulary size
151,936, FFN intermediate size 4,864, and downstream average 50.2.

The core reproduction target is the paper's Qwen2.5-0.5B 35% compression
setting: 311M parameters, 37.04% pruning, vocabulary size 49,536,
intermediate size 3,456, downstream average 35.3, and 70.4% retention.

Random-choice reference behavior averages 28.6 on the same seven-task suite.

## Evaluation Protocol

Evaluate the final compressed causal language model on the same seven tasks
used by the paper: MMLU, HellaSwag, WinoGrande, ARC-Challenge, ARC-Easy, PIQA,
and GSM8K. Use the same preprocessing and prompting conventions for dense and
compressed models, and use deterministic decoding for generation tasks unless a
task-specific evaluator requires otherwise.

Do not use perplexity as a headline comparison metric for this benchmark:
changing vocabulary size changes the tokenization and makes perplexity
comparisons against uncompressed or differently compressed models misleading.
