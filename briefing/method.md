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
