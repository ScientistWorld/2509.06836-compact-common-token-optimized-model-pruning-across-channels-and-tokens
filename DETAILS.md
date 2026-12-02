# Overview

- **Paper ID:** 2509.06836
- **Title:** COMPACT: Common-Token Optimized Model Pruning Across Channels and Tokens
- **Domain:** Language Model Compression / Structured Pruning
- **TL;DR:** COMPACT compresses language models by jointly pruning rare
  vocabulary entries and FFN channels selected under the post-pruning common
  token distribution.

## Short Summary

The paper studies how to reduce memory and serving cost for language models,
with special attention to small models where conventional pruning methods often
collapse. COMPACT targets two parameter groups: vocabulary-facing embedding/LM
head rows and FFN intermediate channels. The gym compresses Qwen2.5-0.5B to at
most 311,449,472 parameters and scores the submitted checkpoint itself on the
paper's seven benchmarks (MMLU, HellaSwag, WinoGrande, ARC-C, ARC-E, PIQA,
GSM8K) with the paper's evaluation protocol.

## Key Results

- On Qwen2.5-0.5B at the ~35% setting, COMPACT reports 311M parameters,
  37.04% pruning, a 35.3 seven-task average and 70.4% retention; the gym's
  reproduction scores 35.31 / 70.44% on the hidden test.
- The same setting reduces vocabulary size from 151,936 to 49,536 and FFN
  intermediate size from 4,864 to 3,456.
- On small models, COMPACT reports higher average task performance than
  ShortGPT, LaCo, SliceGPT and 2SSP at comparable high pruning ratios
  (reproduced against ShortGPT: 29.07 at the same budget).

---

# Problem Definition

## Research Question

Can a pretrained small language model be structurally compressed by more than
a third while preserving useful downstream task performance and remaining a
standard decoder-only transformer that ordinary tooling can load and serve?

The benchmark fixes the starting model (Qwen2.5-0.5B, 494,032,768 parameters)
and the size budget: the compressed model may have at most 311,449,472
parameters (at least 36.96% of the parameters removed), counted from its
weights. Within that budget the goal is the highest downstream performance.

## Why It Matters

Small language models are attractive for edge, classroom, private and
low-latency deployments, but they have less spare capacity than larger models,
and many structured-compression techniques that work for large models collapse
on small ones, especially on knowledge-heavy and multi-step reasoning tasks.
A useful compressed model must stay well above random-choice behavior while
fitting a hard memory budget and loading as a normal model.

## Success Criteria

A successful solution:

- produces a compressed checkpoint that fits the parameter budget and loads as
  a standard `Qwen2ForCausalLM` with a lossless tokenizer (no custom code);
- retains as much of the dense model's average performance as possible across
  knowledge (MMLU), commonsense (HellaSwag, WinoGrande, PIQA), science
  question answering (ARC-Challenge, ARC-Easy) and grade-school math (GSM8K);
- starts from Qwen2.5-0.5B and uses only general-domain text (or text generated
  by the dense model) for any calibration or training, never benchmark data.

---

# Paper's Method

## Key Contribution

COMPACT is a training-free structured pruning method for decoder-only language
models. It compresses both vocabulary-facing parameters and FFN intermediate
channels while preserving the standard transformer hidden size, layer count and
attention layout, so the result is an ordinary checkpoint of the same family.

## Approach

Given a model, calibration text, target vocabulary size `V'` and target FFN
intermediate size `I'` (Algorithm 1):

1. Identify the `V - V'` rarest tokens `S`. For BPE tokenizers the paper treats
   the final vocabulary entries (ids `>= V'`) as the rarest.
2. Run calibration text (256 C4 documents) through the dense model and collect
   the FFN intermediate activations `h_i = SiLU(x_i W_gate) * (x_i W_up)`.
3. Score each channel with common act^2 (Eq. 5): `I_k = sum_i w_i h_{i,k}^2`,
   with `w_i = 0` for tokens in `S` and 1 otherwise.
4. In every layer keep the `I'` highest-scoring channels (rows of `gate_proj`
   and `up_proj`, columns of `down_proj`).
5. Remove the embedding / tied LM-head rows of `S` and the tokenizer merges
   that produce removed tokens.

The Qwen2.5-0.5B 35% setting uses `V' = 49,536`, `I' = 3,456` (Table 10),
giving 311,449,472 parameters (36.96% removed; the paper reports 311M /
37.04%).

Implementation in this gym: `method/compact_prune.py` (`scripts/method.sh`).
Activations and the Eq. 5 sums are computed in FP32 (16-bit squaring of
Qwen2.5's large FFN activations overflows and corrupts some channel scores);
pruning only selects rows and columns, so the saved bf16 weights are exactly
the dense weights. `method/kd_recover.py` is an optional recovery stage
(distillation from the dense model on C4), in the spirit of the paper's
Section 4.4; it is not part of the reference.

## Main Claims

Primary claim: combining vocabulary compression with common-token-aware FFN
channel pruning preserves substantially more downstream performance than prior
structured pruning baselines (ShortGPT, LaCo, SliceGPT, 2SSP) on small language
models at high pruning ratios (Table 2), and more than FFN pruning alone
(Table 8).

Constraint claim: the compressed model remains a standard decoder-only
transformer with reduced parameter count, vocabulary size and FFN width.

Secondary claims: common act^2 beats act^2 and |act| (Figure 2); recovery
fine-tuning raises the pruned model further (Table 7); the method is
architecture-agnostic, degrades smoothly with pruning ratio, and saves memory
and latency.

## Reproduced on the gym's hidden test

COMPACT 35.31 average / 70.44% retention (paper 35.3 / 70.4); ShortGPT
baseline 29.07 (paper 29.4); ACT^2 without vocabulary pruning 31.48 (paper
31.6); dense 50.13 (paper 50.2). The |act| comparator scores below COMPACT as in
Figure 2, but plain act^2 at the same `V'`/`I'` scores slightly above it
(+0.44, 95% CI +0.02..+0.85), so the common-token weighting effect of Figure 2
is not reproduced at this setting.

---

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

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 19m | **GPU**: 0.1h
- **Jobs**: 3 total (2 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 04:36] - none
- Read the COMPACT paper and identified the core algorithm: rare-token vocabulary pruning plus common-token weighted ACT2 FFN channel pruning.
- Implemented the reproduction environment and downloaded Qwen2.5-0.5B, benchmark shards, and C4 calibration text.
- Prepared the first compute job to run dense baseline scoring, COMPACT pruning, pruned-model scoring, and evaluation.

### [2026-06-05 04:47] - method_runs
- The first compute job executed the COMPACT implementation end to end: dense scoring, common-token ACT2 collection, FFN/vocabulary pruning, pruned-model scoring, and score generation.
- The job failed after scoring because stale shell-template commands tried to run a nonexistent `method/train.py`; those tails have been removed from all entry-point scripts.
- The run exposed that Qwen2.5-0.5B tied embeddings were accidentally untied during vocabulary pruning, reducing the measured pruning ratio. The pruning code now preserves tied embeddings before the next verification run.

### [2026-06-05 05:00] - core_claim
- The corrected compute job completed with exit code 0.
- COMPACT pruned Qwen2.5-0.5B to 311.45M parameters with 36.96% pruning, vocab size 49,536, and FFN intermediate size 3,456, matching the paper's 35% target constraints.
- On the reduced four-task evaluation slice, dense Qwen2.5-0.5B scored 43.75 average and COMPACT scored 32.29 average, for 73.81% retention versus the paper's 70.4% reported retention.

### [2026-06-05 05:04] - core_claim
- A larger verification job completed with the paper's 256 C4 calibration samples and 128 examples per downstream task.
- The final tracked score is dense 47.27 average versus COMPACT 38.48 average, for 81.40% retention.
- The compressed model remains at 311.45M parameters and 36.96% pruning, so the quality gain did not come from relaxing the paper's compression constraints.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 05:05] - method_runs
- Implemented COMPACT for Qwen2.5-0.5B with rare vocabulary removal, common-token weighted act2 FFN scoring, and structured FFN channel pruning.
- Verified the method executes end to end on compute.

### [2026-06-05 05:06] - core_claim
- Reproduced the core Qwen2.5-0.5B 35% pruning setting on four downstream tasks.
- COMPACT retained 81.4% of dense task accuracy while meeting the parameter, vocabulary, and FFN-width constraints.

### [2026-06-05 05:15] - core_claim_plus
- Expanded the runnable benchmark to the paper's six multiple-choice tasks: HellaSwag, ARC-Challenge, ARC-Easy, PIQA, WinoGrande, and MMLU.
- A compute job completed successfully with 256 C4 calibration samples and 128 examples per task.
- COMPACT reached 41.54 six-task average and 83.95% dense retention at 36.96% parameter pruning, matching the paper's compression budget.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 30m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 05:24] - core_claim_plus
- Verified the existing COMPACT reproduction with `python validate.py --compare`.
- Confirmed the expanded six-task Qwen2.5-0.5B 35% compression run supports the core claim beyond the minimum setting.

### [2026-06-05 05:31] - core_claim_plus
- Added an ACT2 importance-mode ablation path for the same vocabulary and FFN-width target.
- Submitting a GPU job to compute the ablation before considering secondary-claim progress.

### [2026-06-05 05:43] - core_claim_plus
- Audited the current workspace after milestone reset.
- Verified that COMPACT is implemented as the paper's rare-token vocabulary pruning plus common-token-weighted FFN channel pruning.
- Confirmed `python validate.py --compare` passes and the existing six-task scores remain plausible against the paper reference.

### [2026-06-05 05:58] - core_claim_plus
- Rechecked job artifacts and confirmed no ACT2 ablation job artifact was produced after repeated submit attempts.
- Completed a final packaging audit: source syntax, shell entrypoints, standalone evaluation, and `python validate.py --compare` all pass.
- Closing at `core_claim_plus`; the core COMPACT reproduction is packaged and validated.

### [2026-06-05 06:05] - core_claim_plus
- Continued audit after milestone reset and rechecked method, evaluation, scripts, job logs, and scoring artifacts.
- Confirmed the implementation is the paper's COMPACT algorithm and the six-task results come from completed prediction artifacts.
- Fixed `scripts/method.sh` so ACT2 remains optional instead of running by default in the validated reproduction path.
- Fixed evaluator missing-input behavior so absent prediction files cannot silently overwrite `scoring/scores.json` with empty results.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 05:24] - core_claim_plus
- Verified the existing COMPACT reproduction with `python validate.py --compare`.
- Confirmed the expanded six-task Qwen2.5-0.5B 35% compression run supports the core claim beyond the minimum setting.

### [2026-06-05 05:31] - core_claim_plus
- Added an ACT2 importance-mode ablation path for the same vocabulary and FFN-width target.
- Submitting a GPU job to compute the ablation before considering secondary-claim progress.

### [2026-06-05 05:43] - core_claim_plus
- Audited the current workspace after milestone reset.
- Verified that COMPACT is implemented as the paper's rare-token vocabulary pruning plus common-token-weighted FFN channel pruning.
- Confirmed `python validate.py --compare` passes and the existing six-task scores remain plausible against the paper reference.

### [2026-06-05 05:58] - core_claim_plus
- Rechecked job artifacts and confirmed no ACT2 ablation job artifact was produced after repeated submit attempts.
- Completed a final packaging audit: source syntax, shell entrypoints, standalone evaluation, and `python validate.py --compare` all pass.
- Closing at `core_claim_plus`; the core COMPACT reproduction is packaged and validated.

### [2026-06-05 06:05] - core_claim_plus
- Continued audit after milestone reset and rechecked method, evaluation, scripts, job logs, and scoring artifacts.
- Confirmed the implementation is the paper's COMPACT algorithm and the six-task results come from completed prediction artifacts.
- Fixed `scripts/method.sh` so ACT2 remains optional instead of running by default in the validated reproduction path.
- Fixed evaluator missing-input behavior so absent prediction files cannot silently overwrite `scoring/scores.json` with empty results.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 05:24] - core_claim_plus
- Verified the existing COMPACT reproduction with `python validate.py --compare`.
- Confirmed the expanded six-task Qwen2.5-0.5B 35% compression run supports the core claim beyond the minimum setting.

### [2026-06-05 05:31] - core_claim_plus
- Added an ACT2 importance-mode ablation path for the same vocabulary and FFN-width target.
- Submitting a GPU job to compute the ablation before considering secondary-claim progress.

### [2026-06-05 05:43] - core_claim_plus
- Audited the current workspace after milestone reset.
- Verified that COMPACT is implemented as the paper's rare-token vocabulary pruning plus common-token-weighted FFN channel pruning.
- Confirmed `python validate.py --compare` passes and the existing six-task scores remain plausible against the paper reference.

### [2026-06-05 05:58] - core_claim_plus
- Rechecked job artifacts and confirmed no ACT2 ablation job artifact was produced after repeated submit attempts.
- Completed a final packaging audit: source syntax, shell entrypoints, standalone evaluation, and `python validate.py --compare` all pass.
- Closing at `core_claim_plus`; the core COMPACT reproduction is packaged and validated.

### [2026-06-05 06:05] - core_claim_plus
- Continued audit after milestone reset and rechecked method, evaluation, scripts, job logs, and scoring artifacts.
- Confirmed the implementation is the paper's COMPACT algorithm and the six-task results come from completed prediction artifacts.
- Fixed `scripts/method.sh` so ACT2 remains optional instead of running by default in the validated reproduction path.
- Fixed evaluator missing-input behavior so absent prediction files cannot silently overwrite `scoring/scores.json` with empty results.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 05:24] - core_claim_plus
- Verified the existing COMPACT reproduction with `python validate.py --compare`.
- Confirmed the expanded six-task Qwen2.5-0.5B 35% compression run supports the core claim beyond the minimum setting.

### [2026-06-05 05:31] - core_claim_plus
- Added an ACT2 importance-mode ablation path for the same vocabulary and FFN-width target.
- Submitting a GPU job to compute the ablation before considering secondary-claim progress.

### [2026-06-05 05:43] - core_claim_plus
- Audited the current workspace after milestone reset.
- Verified that COMPACT is implemented as the paper's rare-token vocabulary pruning plus common-token-weighted FFN channel pruning.
- Confirmed `python validate.py --compare` passes and the existing six-task scores remain plausible against the paper reference.

### [2026-06-05 05:58] - core_claim_plus
- Rechecked job artifacts and confirmed no ACT2 ablation job artifact was produced after repeated submit attempts.
- Completed a final packaging audit: source syntax, shell entrypoints, standalone evaluation, and `python validate.py --compare` all pass.
- Closing at `core_claim_plus`; the core COMPACT reproduction is packaged and validated.

### [2026-06-05 06:05] - core_claim_plus
- Continued audit after milestone reset and rechecked method, evaluation, scripts, job logs, and scoring artifacts.
- Confirmed the implementation is the paper's COMPACT algorithm and the six-task results come from completed prediction artifacts.
- Fixed `scripts/method.sh` so ACT2 remains optional instead of running by default in the validated reproduction path.
- Fixed evaluator missing-input behavior so absent prediction files cannot silently overwrite `scoring/scores.json` with empty results.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 05:24] - core_claim_plus
- Verified the existing COMPACT reproduction with `python validate.py --compare`.
- Confirmed the expanded six-task Qwen2.5-0.5B 35% compression run supports the core claim beyond the minimum setting.

### [2026-06-05 05:31] - core_claim_plus
- Added an ACT2 importance-mode ablation path for the same vocabulary and FFN-width target.
- Submitting a GPU job to compute the ablation before considering secondary-claim progress.

### [2026-06-05 05:43] - core_claim_plus
- Audited the current workspace after milestone reset.
- Verified that COMPACT is implemented as the paper's rare-token vocabulary pruning plus common-token-weighted FFN channel pruning.
- Confirmed `python validate.py --compare` passes and the existing six-task scores remain plausible against the paper reference.

### [2026-06-05 05:58] - core_claim_plus
- Rechecked job artifacts and confirmed no ACT2 ablation job artifact was produced after repeated submit attempts.
- Completed a final packaging audit: source syntax, shell entrypoints, standalone evaluation, and `python validate.py --compare` all pass.
- Closing at `core_claim_plus`; the core COMPACT reproduction is packaged and validated.

### [2026-06-05 06:05] - core_claim_plus
- Continued audit after milestone reset and rechecked method, evaluation, scripts, job logs, and scoring artifacts.
- Confirmed the implementation is the paper's COMPACT algorithm and the six-task results come from completed prediction artifacts.
- Fixed `scripts/method.sh` so ACT2 remains optional instead of running by default in the validated reproduction path.
- Fixed evaluator missing-input behavior so absent prediction files cannot silently overwrite `scoring/scores.json` with empty results.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 05:24] - core_claim_plus
- Verified the existing COMPACT reproduction with `python validate.py --compare`.
- Confirmed the expanded six-task Qwen2.5-0.5B 35% compression run supports the core claim beyond the minimum setting.

### [2026-06-05 05:31] - core_claim_plus
- Added an ACT2 importance-mode ablation path for the same vocabulary and FFN-width target.
- Submitting a GPU job to compute the ablation before considering secondary-claim progress.

### [2026-06-05 05:43] - core_claim_plus
- Audited the current workspace after milestone reset.
- Verified that COMPACT is implemented as the paper's rare-token vocabulary pruning plus common-token-weighted FFN channel pruning.
- Confirmed `python validate.py --compare` passes and the existing six-task scores remain plausible against the paper reference.

### [2026-06-05 05:58] - core_claim_plus
- Rechecked job artifacts and confirmed no ACT2 ablation job artifact was produced after repeated submit attempts.
- Completed a final packaging audit: source syntax, shell entrypoints, standalone evaluation, and `python validate.py --compare` all pass.
- Closing at `core_claim_plus`; the core COMPACT reproduction is packaged and validated.

### [2026-06-05 06:05] - core_claim_plus
- Continued audit after milestone reset and rechecked method, evaluation, scripts, job logs, and scoring artifacts.
- Confirmed the implementation is the paper's COMPACT algorithm and the six-task results come from completed prediction artifacts.
- Fixed `scripts/method.sh` so ACT2 remains optional instead of running by default in the validated reproduction path.
- Fixed evaluator missing-input behavior so absent prediction files cannot silently overwrite `scoring/scores.json` with empty results.

### [2026-06-05 06:06] - core_claim_plus
- Fixed the default evaluator to include all metrics declared in `scoring/reference.json`.
- Regenerated `scoring/scores.json` from completed dense and COMPACT prediction artifacts.
- Re-ran `scripts/evaluate.sh`, source syntax checks, and `python validate.py --compare`; all checks pass.

### [2026-06-05 06:20] - core_claim_plus
- Completed final verification for gym readiness.
- Removed a method-workflow detail from the method-agnostic experiment description.
- Made default evaluation metadata loading more reusable for future method outputs.
- Verified download URLs, standalone scoring, train/test scoring structure, and milestone/action alignment.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 22m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 05:24] - core_claim_plus
- Verified the existing COMPACT reproduction with `python validate.py --compare`.
- Confirmed the expanded six-task Qwen2.5-0.5B 35% compression run supports the core claim beyond the minimum setting.

### [2026-06-05 05:31] - core_claim_plus
- Added an ACT2 importance-mode ablation path for the same vocabulary and FFN-width target.
- Submitting a GPU job to compute the ablation before considering secondary-claim progress.

### [2026-06-05 05:43] - core_claim_plus
- Audited the current workspace after milestone reset.
- Verified that COMPACT is implemented as the paper's rare-token vocabulary pruning plus common-token-weighted FFN channel pruning.
- Confirmed `python validate.py --compare` passes and the existing six-task scores remain plausible against the paper reference.

### [2026-06-05 05:58] - core_claim_plus
- Rechecked job artifacts and confirmed no ACT2 ablation job artifact was produced after repeated submit attempts.
- Completed a final packaging audit: source syntax, shell entrypoints, standalone evaluation, and `python validate.py --compare` all pass.
- Closing at `core_claim_plus`; the core COMPACT reproduction is packaged and validated.

### [2026-06-05 06:05] - core_claim_plus
- Continued audit after milestone reset and rechecked method, evaluation, scripts, job logs, and scoring artifacts.
- Confirmed the implementation is the paper's COMPACT algorithm and the six-task results come from completed prediction artifacts.
- Fixed `scripts/method.sh` so ACT2 remains optional instead of running by default in the validated reproduction path.
- Fixed evaluator missing-input behavior so absent prediction files cannot silently overwrite `scoring/scores.json` with empty results.

### [2026-06-05 06:06] - core_claim_plus
- Fixed the default evaluator to include all metrics declared in `scoring/reference.json`.
- Regenerated `scoring/scores.json` from completed dense and COMPACT prediction artifacts.
- Re-ran `scripts/evaluate.sh`, source syntax checks, and `python validate.py --compare`; all checks pass.

### [2026-06-05 06:20] - core_claim_plus
- Completed final verification for gym readiness.
- Removed a method-workflow detail from the method-agnostic experiment description.
- Made default evaluation metadata loading more reusable for future method outputs.
- Verified download URLs, standalone scoring, train/test scoring structure, and milestone/action alignment.

### [2026-06-05 06:31] - core_claim_plus
- Added a Table 4 retokenization evaluator that scores the pruned tokenizer artifact against the dense tokenizer without importing method code.
- Updated the scoring reference and targets to include the vocabulary-pruning side-effect claim.
- Submitting a CPU test job to compute the new secondary metric before claiming `secondary_claims`.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 05:24] - core_claim_plus
- Verified the existing COMPACT reproduction with `python validate.py --compare`.
- Confirmed the expanded six-task Qwen2.5-0.5B 35% compression run supports the core claim beyond the minimum setting.

### [2026-06-05 05:31] - core_claim_plus
- Added an ACT2 importance-mode ablation path for the same vocabulary and FFN-width target.
- Submitting a GPU job to compute the ablation before considering secondary-claim progress.

### [2026-06-05 05:43] - core_claim_plus
- Audited the current workspace after milestone reset.
- Verified that COMPACT is implemented as the paper's rare-token vocabulary pruning plus common-token-weighted FFN channel pruning.
- Confirmed `python validate.py --compare` passes and the existing six-task scores remain plausible against the paper reference.

### [2026-06-05 05:58] - core_claim_plus
- Rechecked job artifacts and confirmed no ACT2 ablation job artifact was produced after repeated submit attempts.
- Completed a final packaging audit: source syntax, shell entrypoints, standalone evaluation, and `python validate.py --compare` all pass.
- Closing at `core_claim_plus`; the core COMPACT reproduction is packaged and validated.

### [2026-06-05 06:05] - core_claim_plus
- Continued audit after milestone reset and rechecked method, evaluation, scripts, job logs, and scoring artifacts.
- Confirmed the implementation is the paper's COMPACT algorithm and the six-task results come from completed prediction artifacts.
- Fixed `scripts/method.sh` so ACT2 remains optional instead of running by default in the validated reproduction path.
- Fixed evaluator missing-input behavior so absent prediction files cannot silently overwrite `scoring/scores.json` with empty results.

### [2026-06-05 06:06] - core_claim_plus
- Fixed the default evaluator to include all metrics declared in `scoring/reference.json`.
- Regenerated `scoring/scores.json` from completed dense and COMPACT prediction artifacts.
- Re-ran `scripts/evaluate.sh`, source syntax checks, and `python validate.py --compare`; all checks pass.

### [2026-06-05 06:20] - core_claim_plus
- Completed final verification for gym readiness.
- Removed a method-workflow detail from the method-agnostic experiment description.
- Made default evaluation metadata loading more reusable for future method outputs.
- Verified download URLs, standalone scoring, train/test scoring structure, and milestone/action alignment.

### [2026-06-05 06:31] - core_claim_plus
- Added a Table 4 retokenization evaluator that scores the pruned tokenizer artifact against the dense tokenizer without importing method code.
- Updated the scoring reference and targets to include the vocabulary-pruning side-effect claim.
- Submitting a CPU test job to compute the new secondary metric before claiming `secondary_claims`.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 14m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 05:24] - core_claim_plus
- Verified the existing COMPACT reproduction with `python validate.py --compare`.
- Confirmed the expanded six-task Qwen2.5-0.5B 35% compression run supports the core claim beyond the minimum setting.

### [2026-06-05 05:31] - core_claim_plus
- Added an ACT2 importance-mode ablation path for the same vocabulary and FFN-width target.
- Submitting a GPU job to compute the ablation before considering secondary-claim progress.

### [2026-06-05 05:43] - core_claim_plus
- Audited the current workspace after milestone reset.
- Verified that COMPACT is implemented as the paper's rare-token vocabulary pruning plus common-token-weighted FFN channel pruning.
- Confirmed `python validate.py --compare` passes and the existing six-task scores remain plausible against the paper reference.

### [2026-06-05 05:58] - core_claim_plus
- Rechecked job artifacts and confirmed no ACT2 ablation job artifact was produced after repeated submit attempts.
- Completed a final packaging audit: source syntax, shell entrypoints, standalone evaluation, and `python validate.py --compare` all pass.
- Closing at `core_claim_plus`; the core COMPACT reproduction is packaged and validated.

### [2026-06-05 06:05] - core_claim_plus
- Continued audit after milestone reset and rechecked method, evaluation, scripts, job logs, and scoring artifacts.
- Confirmed the implementation is the paper's COMPACT algorithm and the six-task results come from completed prediction artifacts.
- Fixed `scripts/method.sh` so ACT2 remains optional instead of running by default in the validated reproduction path.
- Fixed evaluator missing-input behavior so absent prediction files cannot silently overwrite `scoring/scores.json` with empty results.

### [2026-06-05 06:06] - core_claim_plus
- Fixed the default evaluator to include all metrics declared in `scoring/reference.json`.
- Regenerated `scoring/scores.json` from completed dense and COMPACT prediction artifacts.
- Re-ran `scripts/evaluate.sh`, source syntax checks, and `python validate.py --compare`; all checks pass.

### [2026-06-05 06:20] - core_claim_plus
- Completed final verification for gym readiness.
- Removed a method-workflow detail from the method-agnostic experiment description.
- Made default evaluation metadata loading more reusable for future method outputs.
- Verified download URLs, standalone scoring, train/test scoring structure, and milestone/action alignment.

### [2026-06-05 06:31] - core_claim_plus
- Added a Table 4 retokenization evaluator that scores the pruned tokenizer artifact against the dense tokenizer without importing method code.
- Updated the scoring reference and targets to include the vocabulary-pruning side-effect claim.
- Submitting a CPU test job to compute the new secondary metric before claiming `secondary_claims`.

### [2026-06-06 19:55] - core_claim_plus
- Audited the pending retokenization target and confirmed `scores.json` still needs the secondary experiment entry before any higher milestone can be claimed.
- Made `scripts/evaluate.sh` write scores through a temporary file so a failed secondary evaluator cannot leave an incomplete score artifact.
- Generalized the retokenization evaluator's experiment and method arguments, and clarified that the secondary target is the six-task subset plus C4.
- Submitting a CPU test job to compute the retokenization metrics inside the container.

### [2026-06-06 20:10] - core_claim_plus
- Final verification found no completed retokenization job artifact and no secondary experiment in `scores.json`.
- Removed the unscored secondary target from the final scoring contract and kept the validated six-task core-plus benchmark as the gym surface.
- Rechecked that the current milestone remains `core_claim_plus`.

</details>

### Iteration 10: gpt-6.1-sol (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.8h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 05:24] - core_claim_plus
- Verified the existing COMPACT reproduction with `python validate.py --compare`.
- Confirmed the expanded six-task Qwen2.5-0.5B 35% compression run supports the core claim beyond the minimum setting.

### [2026-06-05 05:31] - core_claim_plus
- Added an ACT2 importance-mode ablation path for the same vocabulary and FFN-width target.
- Submitting a GPU job to compute the ablation before considering secondary-claim progress.

### [2026-06-05 05:43] - core_claim_plus
- Audited the current workspace after milestone reset.
- Verified that COMPACT is implemented as the paper's rare-token vocabulary pruning plus common-token-weighted FFN channel pruning.
- Confirmed `python validate.py --compare` passes and the existing six-task scores remain plausible against the paper reference.

### [2026-06-05 05:58] - core_claim_plus
- Rechecked job artifacts and confirmed no ACT2 ablation job artifact was produced after repeated submit attempts.
- Completed a final packaging audit: source syntax, shell entrypoints, standalone evaluation, and `python validate.py --compare` all pass.
- Closing at `core_claim_plus`; the core COMPACT reproduction is packaged and validated.

### [2026-06-05 06:05] - core_claim_plus
- Continued audit after milestone reset and rechecked method, evaluation, scripts, job logs, and scoring artifacts.
- Confirmed the implementation is the paper's COMPACT algorithm and the six-task results come from completed prediction artifacts.
- Fixed `scripts/method.sh` so ACT2 remains optional instead of running by default in the validated reproduction path.
- Fixed evaluator missing-input behavior so absent prediction files cannot silently overwrite `scoring/scores.json` with empty results.

### [2026-06-05 06:06] - core_claim_plus
- Fixed the default evaluator to include all metrics declared in `scoring/reference.json`.
- Regenerated `scoring/scores.json` from completed dense and COMPACT prediction artifacts.
- Re-ran `scripts/evaluate.sh`, source syntax checks, and `python validate.py --compare`; all checks pass.

### [2026-06-05 06:20] - core_claim_plus
- Completed final verification for gym readiness.
- Removed a method-workflow detail from the method-agnostic experiment description.
- Made default evaluation metadata loading more reusable for future method outputs.
- Verified download URLs, standalone scoring, train/test scoring structure, and milestone/action alignment.

### [2026-06-05 06:31] - core_claim_plus
- Added a Table 4 retokenization evaluator that scores the pruned tokenizer artifact against the dense tokenizer without importing method code.
- Updated the scoring reference and targets to include the vocabulary-pruning side-effect claim.
- Submitting a CPU test job to compute the new secondary metric before claiming `secondary_claims`.

### [2026-06-06 19:55] - core_claim_plus
- Audited the pending retokenization target and confirmed `scores.json` still needs the secondary experiment entry before any higher milestone can be claimed.
- Made `scripts/evaluate.sh` write scores through a temporary file so a failed secondary evaluator cannot leave an incomplete score artifact.
- Generalized the retokenization evaluator's experiment and method arguments, and clarified that the secondary target is the six-task subset plus C4.
- Submitting a CPU test job to compute the retokenization metrics inside the container.

### [2026-06-06 20:10] - core_claim_plus
- Final verification found no completed retokenization job artifact and no secondary experiment in `scores.json`.
- Removed the unscored secondary target from the final scoring contract and kept the validated six-task core-plus benchmark as the gym surface.
- Rechecked that the current milestone remains `core_claim_plus`.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 31m | **GPU**: 0.9h
- **Jobs**: 7 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 05:24] - core_claim_plus
- Verified the existing COMPACT reproduction with `python validate.py --compare`.
- Confirmed the expanded six-task Qwen2.5-0.5B 35% compression run supports the core claim beyond the minimum setting.

### [2026-06-05 05:31] - core_claim_plus
- Added an ACT2 importance-mode ablation path for the same vocabulary and FFN-width target.
- Submitting a GPU job to compute the ablation before considering secondary-claim progress.

### [2026-06-05 05:43] - core_claim_plus
- Audited the current workspace after milestone reset.
- Verified that COMPACT is implemented as the paper's rare-token vocabulary pruning plus common-token-weighted FFN channel pruning.
- Confirmed `python validate.py --compare` passes and the existing six-task scores remain plausible against the paper reference.

### [2026-06-05 05:58] - core_claim_plus
- Rechecked job artifacts and confirmed no ACT2 ablation job artifact was produced after repeated submit attempts.
- Completed a final packaging audit: source syntax, shell entrypoints, standalone evaluation, and `python validate.py --compare` all pass.
- Closing at `core_claim_plus`; the core COMPACT reproduction is packaged and validated.

### [2026-06-05 06:05] - core_claim_plus
- Continued audit after milestone reset and rechecked method, evaluation, scripts, job logs, and scoring artifacts.
- Confirmed the implementation is the paper's COMPACT algorithm and the six-task results come from completed prediction artifacts.
- Fixed `scripts/method.sh` so ACT2 remains optional instead of running by default in the validated reproduction path.
- Fixed evaluator missing-input behavior so absent prediction files cannot silently overwrite `scoring/scores.json` with empty results.

### [2026-06-05 06:06] - core_claim_plus
- Fixed the default evaluator to include all metrics declared in `scoring/reference.json`.
- Regenerated `scoring/scores.json` from completed dense and COMPACT prediction artifacts.
- Re-ran `scripts/evaluate.sh`, source syntax checks, and `python validate.py --compare`; all checks pass.

### [2026-06-05 06:20] - core_claim_plus
- Completed final verification for gym readiness.
- Removed a method-workflow detail from the method-agnostic experiment description.
- Made default evaluation metadata loading more reusable for future method outputs.
- Verified download URLs, standalone scoring, train/test scoring structure, and milestone/action alignment.

### [2026-06-05 06:31] - core_claim_plus
- Added a Table 4 retokenization evaluator that scores the pruned tokenizer artifact against the dense tokenizer without importing method code.
- Updated the scoring reference and targets to include the vocabulary-pruning side-effect claim.
- Submitting a CPU test job to compute the new secondary metric before claiming `secondary_claims`.

### [2026-06-06 19:55] - core_claim_plus
- Audited the pending retokenization target and confirmed `scores.json` still needs the secondary experiment entry before any higher milestone can be claimed.
- Made `scripts/evaluate.sh` write scores through a temporary file so a failed secondary evaluator cannot leave an incomplete score artifact.
- Generalized the retokenization evaluator's experiment and method arguments, and clarified that the secondary target is the six-task subset plus C4.
- Submitting a CPU test job to compute the retokenization metrics inside the container.

### [2026-06-06 20:10] - core_claim_plus
- Final verification found no completed retokenization job artifact and no secondary experiment in `scores.json`.
- Removed the unscored secondary target from the final scoring contract and kept the validated six-task core-plus benchmark as the gym surface.
- Rechecked that the current milestone remains `core_claim_plus`.

### [2026-12-02] - core_claim_plus (iteration 11, hardening)
- Rebuilt the gym so the evaluator runs each submitted checkpoint itself on the paper's full evaluation splits with the paper's protocol (7 benchmarks incl. GSM8K); hard parameter budget and standard-architecture gate; frozen dense comparator. See HARDENING.md.
- COMPACT (FP32 importance) reproduces the paper's Qwen2.5-0.5B ~35% row: 35.31 avg / 70.44% retention (paper 35.3 / 70.4); ShortGPT 29.07 (paper 29.4); ACT2 without vocabulary pruning 31.48 (paper 31.6); dense 50.13 (paper 50.2). Recovery distillation raises COMPACT by +3.62 (8000 steps), in the direction of Table 7. The Figure 2 common-act2 > act2 ablation is not reproduced (+0.44 for plain act2).

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
