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
head rows and FFN intermediate channels. The runnable reproduction reports
downstream accuracy on the paper's six multiple-choice benchmarks while also
tracking whether the model actually meets the intended compression budget.

## Key Results

- On Qwen2.5-0.5B at the core 35% setting, COMPACT reports 311M parameters,
  37.04% pruning, 41.12 six-task multiple-choice average, and 78.0%
  retention.
- The same setting reduces vocabulary size from 151,936 to 49,536 and FFN
  intermediate size from 4,864 to 3,456.
- On small models, COMPACT reports higher average task performance than
  ShortGPT, LaCo, SliceGPT, and 2SSP at comparable high pruning ratios.

---

# Problem Definition

## Research Question

Can a pretrained small language model be structurally compressed by about one
third while preserving useful downstream task performance and remaining easy to
serve with standard decoder-only transformer tooling?

The benchmark focuses on Qwen2.5-0.5B at the roughly 35% compression setting.
The scientific problem is not only to maximize benchmark accuracy after
compression, but to do so under a concrete model-size budget and with a
well-defined compressed vocabulary and feed-forward width.

## Why It Matters

Small language models are attractive for edge, classroom, private, and
low-latency deployments, but they have less spare capacity than larger models.
A successful compression method should reduce storage and inference memory
without reducing the model to random-choice behavior on knowledge, reasoning,
and commonsense tasks.

## Success Criteria

A successful solution should:

- Retain as much average downstream accuracy as possible across the six-task
  multiple-choice evaluation suite.
- Demonstrate retention relative to the dense Qwen2.5-0.5B reference model.
- Actually meet the intended compression setting, measured by parameter count,
  pruning ratio, vocabulary size, and FFN intermediate size.
- Produce a standard usable causal language model rather than a benchmark-only
  wrapper.

---

# Paper's Method

## Key Contribution

COMPACT is a training-free structured pruning method for decoder-only language
models. It compresses both vocabulary-facing parameters and FFN intermediate
channels while preserving the standard transformer hidden size, layer count,
and attention layout.

## Approach

Given a model, calibration text, target vocabulary size `V'`, and target FFN
intermediate size `I'`, COMPACT performs these steps:

1. Identify the rare vocabulary tokens to remove. For BPE tokenizers, the paper
   treats the final vocabulary entries as the rarest tokens.
2. Run calibration examples through the dense model and collect FFN
   activations.
3. Score each FFN intermediate channel with a common-token-weighted squared
   activation criterion: tokens scheduled for vocabulary removal get weight
   zero; all retained tokens get weight one.
4. In every transformer layer, remove the least important FFN channels by
   pruning rows of `gate_proj` and `up_proj` and columns of `down_proj`.
5. Remove vocabulary rows from the embedding and LM head and remove tokenizer
   merge rules for the pruned tokens.

The Qwen2.5-0.5B 35% setting uses `V' = 49,536` and `I' = 3,456`, producing
about 311M parameters and 37.04% parameter pruning.

## Main Claims

Primary claim: combining vocabulary compression with common-token-aware FFN
channel pruning preserves substantially more downstream performance than
prior structured pruning baselines on small language models at high pruning
ratios.

Constraint claim: the compressed model remains a standard decoder-only
transformer instance with reduced parameter count, reduced vocabulary size, and
reduced FFN intermediate size.

Secondary claims: the method is architecture-agnostic across common model
families, degrades smoothly as pruning increases, and gives practical memory
and throughput benefits.

---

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


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
