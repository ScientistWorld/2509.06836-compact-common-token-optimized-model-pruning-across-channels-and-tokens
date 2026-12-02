# Progress

## Current state (iteration 11, hardening) - supersedes the history below

- The gym's contract is now a submitted checkpoint under `submissions/<name>/`;
  `eval/train` and `eval/test` run it themselves (see `briefing/evaluation.md`,
  `submissions/README.md`, `HARDENING.md`). The prediction-file pipeline
  described below (`method/predict_mc.py`, `eval/evaluate_predictions.py`,
  worst-task / answer-balanced metrics, 128-prefix slices) was removed.
- Hidden test (full official eval splits, paper protocol): COMPACT 35.31 avg /
  70.44% retention, ShortGPT 29.07, ACT2 without vocabulary pruning 31.48,
  dense 50.13. Development split: 35.84 / 29.16 / 31.58.
- `scripts/run.sh` rebuilds the reference and baselines from scratch and scores
  them (`FORCE_REPRUNE=1 scripts/reproduce.sh`); a rerun reproduced every number
  exactly.

## History (iterations 1-10)

## What Works

- Paper analysis is complete for the core claim.
- The environment now contains a direct COMPACT implementation for Qwen2.5-0.5B: tail vocabulary removal, common-token weighted squared FFN activation scoring, per-layer FFN intermediate channel pruning, and standard Hugging Face model export.
- The method implementation now also exposes an `act2` activation-importance mode for the same vocabulary and FFN-size target, enabling a direct ablation against COMPACT's common-token weighting.
- The continuation audit verified the existing implementation, evaluation separation, scoring files, scripts, and environment setup. No surrogate method or hardcoded score path was found.
- A second continuation audit kept ACT2 as an explicit optional ablation (`RUN_ACT2_ABLATION=1`) but removed it from the default `scripts/reproduce.sh` path so the reusable reproduction matches the validated core benchmark.
- The evaluator now fails closed when prediction files are missing and scores any non-random method names present in prediction artifacts, which prevents accidental empty-score overwrites and improves future-agent reuse.
- Data/model downloads are staged under `data/downloads/`: Qwen2.5-0.5B, C4 calibration text, and HellaSwag/ARC-Challenge/ARC-Easy/PIQA/WinoGrande/MMLU resources.
- `scripts/reproduce.sh` runs the dense baseline scorer, COMPACT method, and evaluator. The first compute job confirmed that the paper's algorithm executes end to end on the reduced setting.
- Entry-point scripts no longer contain the stale template commands that caused the first job to exit after producing scores.
- The corrected COMPACT run completed successfully and satisfies both sides of the core claim: downstream retention under the target parameter, vocabulary, and FFN-width constraints.
- The audit continuation expanded the benchmark from four to six paper multiple-choice tasks by adding ARC-Challenge and PIQA. The expanded compute job completed with exit code 0.
- The default evaluator now writes every metric declared in `scoring/reference.json`, including worst-task and answer-balanced accuracy, so `scoring/scores.json` fully matches the reusable scoring contract.
- `scripts/evaluate.sh` writes through a temporary score file so failed scoring cannot overwrite a complete score artifact.

## Results

- Corrected smoke job on 24 examples per task and 32 calibration samples: dense average 43.75, COMPACT average 32.29, retention 73.81%, 311.45M parameters, 36.96% pruning, vocab size 49,536, intermediate size 3,456.
- Larger verification job on 128 examples per task and 256 calibration samples: dense average 47.27, COMPACT average 38.48, retention 81.40%, 311.45M parameters, 36.96% pruning, vocab size 49,536, intermediate size 3,456.
- Expanded six-task job on 128 examples per task and 256 calibration samples: dense average 49.48, COMPACT average 41.54, retention 83.95%, 311.45M parameters, 36.96% pruning, vocab size 49,536, intermediate size 3,456.
- Expanded six-task per-task accuracies:
  - Dense: ARC-Challenge 34.38, ARC-Easy 57.03, HellaSwag 42.19, MMLU 35.94, PIQA 73.44, WinoGrande 53.91.
  - COMPACT: ARC-Challenge 25.78, ARC-Easy 39.06, HellaSwag 33.59, MMLU 25.00, PIQA 69.53, WinoGrande 56.25.
- Paper reference target for Qwen2.5-0.5B at the 35% setting on the same six multiple-choice tasks: downstream average 41.12, retention 78.0%, 311M parameters, 37.04% pruning, vocab size 49,536, intermediate size 3,456.
- `python validate.py --compare` passes with the corrected `scoring/scores.json`.
- Final default scores include downstream average, worst-task accuracy, answer-balanced accuracy, retention, parameter count, pruning ratio, retained vocabulary size, and retained FFN intermediate size for both dense and COMPACT prediction artifacts.
- The unscored retokenization target proposed during an intermediate audit was removed during final verification so `TARGETS.md`, `EXPERIMENTS.md`, `reference.json`, and `scores.json` describe the same completed experiment set.

## Remaining

- Core claim plus expanded multiple-choice coverage is complete.
- Further expansion would add the ACT2 ablation, GSM8K generation, vocabulary retokenization scoring, additional target compression ratios, or additional model families.

## Issues

- No public code release was found in a quick search, so the implementation is from the paper algorithm.
- Full model execution cannot be tested on the login node because the ML stack is not installed locally and heavy model work belongs on compute nodes.
- First submission failed during the container portability check because the base image used GHCR. Fixed by switching to the Docker Hub `astral/uv:python3.11-bookworm-slim` image.
- The first compute job exited with code 2 after successful scoring because old script-template tails invoked `python /home/user/method/train.py`. Removed those tails.
- The first COMPACT export untied Qwen2.5-0.5B's input/output embeddings and therefore underreported pruning. Fixed by detecting `tie_word_embeddings` and retying weights after vocabulary pruning.
- The corrected job stderr contains only scheduler retry notices and Transformers cache deprecation warnings; the job itself completed with exit code 0.
- The larger verification job completed with exit code 0; stderr contains only Transformers cache deprecation warnings.
- The expanded six-task job completed with exit code 0; stderr contains only Transformers cache deprecation warnings.
- The root `README.md`, `manifest.json`, and `protocol.md` currently appear as system-owned character devices, so broad `git diff`/`git add .` commands fail. Targeted git commands on reproduction files still work; these unrelated root artifacts were left untouched.
- No ACT2 ablation job artifact was produced after repeated `action: submit` attempts, so `secondary_claims` is not claimed. The ACT2 code path remains available for future runs via `RUN_ACT2_ABLATION=1`, but `scoring/scores.json` intentionally reports only completed dense and COMPACT results.
- A missing-prediction smoke check exits with an error before writing scores, while the normal `scripts/evaluate.sh && python validate.py --compare` path still passes.
- The default evaluator initially omitted two secondary scoring metrics that were present in `reference.json`; this was fixed and scores were regenerated from the existing prediction artifacts.

## Deviations from Paper

<!-- Do not edit this section unless you deviated from the paper's original setup.
     For each deviation, document: what the paper used, what you substituted, and why.

     ACCEPTABLE deviations (data/resource/scale substitutions — milestones still valid):
       - Replaced a proprietary dataset with a public one
       - Used a smaller model of the same architecture
       - Scaled down training (fewer epochs, smaller batch)
       - Used a different library for the same algorithm

     UNACCEPTABLE deviations (algorithm substitutions — milestones above 'none' are void):
       - Replaced the paper's algorithm with a fundamentally different one
       - Wrote a generic model trained to approximate the method's outputs
         instead of implementing the method's computational steps

     The test: could someone reading your code identify which algorithm from
     the paper you implemented? If not, you replaced the method. -->

- Evaluation scale: the current benchmark uses the six multiple-choice downstream tasks from the paper and omits GSM8K generation. This preserves the classification evaluation style while keeping the environment lightweight.
- Calibration scale: the final default run uses the paper's 256 C4 calibration samples.
