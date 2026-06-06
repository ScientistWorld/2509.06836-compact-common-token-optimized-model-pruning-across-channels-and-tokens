# Evaluation

## Metrics

Benefit metrics:

- `downstream_avg`: arithmetic mean accuracy over MMLU, HellaSwag,
  WinoGrande, ARC-Challenge, ARC-Easy, and PIQA. Higher is better.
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
the six-task multiple-choice average.

## Baselines and Targets

The dense reference is Qwen2.5-0.5B with 494M parameters, vocabulary size
151,936, FFN intermediate size 4,864, and six-task downstream average 52.72.

The core reproduction target is the paper's Qwen2.5-0.5B 35% compression
setting: 311M parameters, 37.04% pruning, vocabulary size 49,536,
intermediate size 3,456, six-task downstream average 41.12, and 78.0%
retention.

Random-choice reference behavior averages 33.3 on the same six-task suite.

## Evaluation Protocol

Evaluate the final compressed causal language model on the six multiple-choice
tasks used by the paper: MMLU, HellaSwag, WinoGrande, ARC-Challenge, ARC-Easy,
and PIQA. Use the same preprocessing and prompting conventions for dense and
compressed models. GSM8K is omitted from the runnable benchmark because it
requires a separate generative exact-match evaluator.

Do not use perplexity as a headline comparison metric for this benchmark:
changing vocabulary size changes the tokenization and makes perplexity
comparisons against uncompressed or differently compressed models misleading.

## Output Contract

`scripts/evaluate.sh` scores JSONL prediction files under `tmp/predictions/`.
Each row must contain `method`, `task`, `id`, `prediction`, and `answer`.
Future methods should either include compression metadata in their rows
(`param_count_M`, `pruning_ratio`, `target_vocab_size`,
`target_intermediate_size`) or write a sidecar metadata file next to their
prediction file. The evaluator ignores rows whose method is `random`.
