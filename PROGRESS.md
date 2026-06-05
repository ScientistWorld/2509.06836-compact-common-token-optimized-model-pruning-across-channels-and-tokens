# Progress

## What Works

- Paper analysis is complete for the core claim.
- The environment now contains a direct COMPACT implementation for Qwen2.5-0.5B: tail vocabulary removal, common-token weighted squared FFN activation scoring, per-layer FFN intermediate channel pruning, and standard Hugging Face model export.
- Data/model downloads are staged under `data/downloads/`: Qwen2.5-0.5B, C4 calibration text, and HellaSwag/ARC-Easy/WinoGrande/MMLU shards.
- `scripts/reproduce.sh` runs the dense baseline scorer, COMPACT method, and evaluator. The actual model execution is reserved for the compute job.

## Results

- No reproduced scores yet. The first job will write `scoring/scores.json`.
- Paper reference target for Qwen2.5-0.5B at the 35% setting: downstream average 35.3, retention 70.4%, 311M parameters, 37.04% pruning, vocab size 49,536, intermediate size 3,456.

## Remaining

- Run the first compute job and inspect whether COMPACT executes end to end.
- If the method runs, compare pruned-model quality and compression against the dense baseline and paper reference.
- Iterate if tokenizer pruning or model export needs compatibility fixes.

## Issues

- No public code release was found in a quick search, so the implementation is from the paper algorithm.
- Full model execution cannot be tested on the login node because the ML stack is not installed locally and heavy model work belongs on compute nodes.
- First submission failed during the container portability check because the base image used GHCR. Fixed by switching to the Docker Hub `astral/uv:python3.11-bookworm-slim` image.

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
