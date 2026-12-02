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
