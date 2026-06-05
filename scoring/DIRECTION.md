# Research Direction

## Research Problem

This benchmark studies structured compression of a pretrained small causal
language model. The question is how to remove a large fraction of parameters
while preserving downstream task behavior and producing a model that remains
practical to serve.

## Core Contribution

The research direction is compression that changes model structure under a
fixed small-model budget. Improvements should address how to choose and apply
structured removals so that the compressed model keeps useful language
capability.

## Approach Scope

Work within single-model structured compression of Qwen2.5-0.5B. Methods may
change pruning criteria, calibration strategy, budget allocation, recovery
training, or other compression decisions, provided the final model meets the
same reported budget metrics.

## Out of Bounds

- Switching to a larger, newer, or instruction-tuned base model.
- Reporting an uncompressed or lightly compressed model as a high-compression
  result.
- Using an ensemble or retrieval system to replace the compressed model.
- Optimizing only benchmark prompting while leaving compression unchanged.
- Training on evaluation labels or examples.
