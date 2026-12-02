# Evaluation

## What a method submits

A method writes one directory per variant, `submissions/<method_name>/`,
holding a Hugging Face causal-LM checkpoint (`config.json`, `*.safetensors`,
tokenizer files). The evaluators score every directory there; they read
nothing else from a method (no prediction files, metadata or self-reported
numbers). See `submissions/README.md`.

A submission is valid only if it

- loads with `Qwen2ForCausalLM.from_pretrained(dir, use_safetensors=True)`
  (`model_type: qwen2`; no `auto_map` / custom code; no `quantization_config`),
  with no missing tensors and only finite floating-point weights;
- has at most **311,449,472 parameters**, counted from the loaded weights
  (tied embeddings counted once);
- has a tokenizer (`AutoTokenizer.from_pretrained(dir)`) whose encode/decode
  round trip reproduces the input text (up to NFC normalization), and whose ids
  fit the embedding matrix;
- produces finite log-likelihoods.

An invalid submission is a failed run: it receives the worst value (0) of every
scored metric.

## Protocol

The evaluator runs the model itself, in bf16, with a fixed zero-shot
LM-Evaluation-Harness-style protocol: MMLU (multiple-choice letters, `acc`),
HellaSwag, ARC-Challenge, ARC-Easy and PIQA (log-likelihood of each choice,
length-normalized `acc_norm`), WinoGrande (partial scoring, `acc`) and GSM8K
(5 fixed exemplars, greedy generation up to 256 tokens, strict `#### <number>`
match). Special tokens are never added.

- **Development scores** (`scripts/evaluate_train.sh` -> `scoring/scores_train.json`,
  `scripts/evaluate.sh` -> `scoring/scores.json`): fixed subsets of the
  benchmarks' official training splits (about 11k items).
- **Hidden test** (`scripts/evaluate_test.sh` -> `scoring/scores_test.json`):
  the full official evaluation splits (about 32k items). Both run with no
  arguments, need one GPU, and take a few minutes per submission.

## Metrics

Scored:

- `downstream_avg` (coefficient 1.0): mean score over the seven benchmarks.
- `downstream_retention_pct` (0.5): `100 * downstream_avg / dense downstream_avg`,
  with the dense Qwen2.5-0.5B numbers frozen by the evaluator on the same items.

Reported, coefficient 0: per-benchmark scores, `hard_task_avg` (mean of MMLU
and GSM8K), and the structural record `param_count_m`, `pruning_ratio_pct`,
`vocab_size`, `intermediate_size`. The size budget is a pass/fail constraint;
using fewer parameters than the budget is not rewarded.

## Reference points (hidden test)

| model | params | downstream_avg | retention |
|---|---:|---:|---:|
| dense Qwen2.5-0.5B (not a valid submission) | 494.0M | 50.13 | 100 |
| reference compressed model | 311.45M | 35.31 | 70.44 |
| depth-pruning baseline | 300.17M | 29.07 | 57.99 |
| FFN-only pruning baseline | 311.40M | 31.48 | 62.80 |
| random guessing | - | 28.6 | 57.0 |

Paired differences of about 0.6 points in `downstream_avg` are the test's
95% resolution; re-running the reference pipeline with a different calibration
sample moves it by up to about 0.4.

Perplexity is not used: changing the vocabulary changes tokenization, which
makes perplexities incomparable across models.
