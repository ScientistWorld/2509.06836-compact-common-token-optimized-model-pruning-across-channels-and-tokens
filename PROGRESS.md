# Progress

## What Works

- Paper analysis is complete for the core claim.
- The environment now contains a direct COMPACT implementation for Qwen2.5-0.5B: tail vocabulary removal, common-token weighted squared FFN activation scoring, per-layer FFN intermediate channel pruning, and standard Hugging Face model export.
- Data/model downloads are staged under `data/downloads/`: Qwen2.5-0.5B, C4 calibration text, and HellaSwag/ARC-Easy/WinoGrande/MMLU shards.
- `scripts/reproduce.sh` runs the dense baseline scorer, COMPACT method, and evaluator. The first compute job confirmed that the paper's algorithm executes end to end on the reduced setting.
- Entry-point scripts no longer contain the stale template commands that caused the first job to exit after producing scores.

## Results

- First smoke job, before the tied-embedding fix, produced provisional reduced-suite scores: dense average 43.75, COMPACT average 32.29, retention 73.81%, 355.83M parameters, 27.97% pruning.
- Those COMPACT numbers are not final because Qwen2.5-0.5B uses tied input/output embeddings and the first implementation accidentally untied them during vocabulary pruning. The pruning code now preserves tied embeddings, which should bring the parameter count close to the paper's 311M target.
- Paper reference target for Qwen2.5-0.5B at the 35% setting: downstream average 35.3, retention 70.4%, 311M parameters, 37.04% pruning, vocab size 49,536, intermediate size 3,456.

## Remaining

- Rerun the smoke job after the tied-embedding fix and verify that the exported COMPACT checkpoint reaches the intended pruning ratio.
- If the corrected method run succeeds, compare pruned-model quality and compression against the dense baseline and paper reference and decide whether to expand calibration/evaluation scale.
- Iterate if tokenizer pruning or model export needs compatibility fixes.

## Issues

- No public code release was found in a quick search, so the implementation is from the paper algorithm.
- Full model execution cannot be tested on the login node because the ML stack is not installed locally and heavy model work belongs on compute nodes.
- First submission failed during the container portability check because the base image used GHCR. Fixed by switching to the Docker Hub `astral/uv:python3.11-bookworm-slim` image.
- The first compute job exited with code 2 after successful scoring because old script-template tails invoked `python /home/user/method/train.py`. Removed those tails.
- The first COMPACT export untied Qwen2.5-0.5B's input/output embeddings and therefore underreported pruning. Fixed by detecting `tie_word_embeddings` and retying weights after vocabulary pruning.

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

- Evaluation scale: the first job uses a small subset of four downstream multiple-choice tasks instead of the paper's full seven-task LM Evaluation Harness suite. This preserves the evaluation style while keeping the first run inside a smoke-test budget.
- Calibration scale: the first job uses 32 C4 samples by default rather than the paper's 256 samples. The paper reports that small calibration sets are still effective, and this setting is used only for the initial end-to-end reproduction run.
