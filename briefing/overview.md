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
