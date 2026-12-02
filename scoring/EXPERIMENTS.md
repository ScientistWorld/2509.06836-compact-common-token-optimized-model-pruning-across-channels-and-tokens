# Experiment Overview

## qwen25_05b_35pct

Asks how much downstream capability a small pretrained language model keeps
after it is structurally compressed to a fixed, aggressive size budget: at most
311,449,472 parameters, starting from the 494M-parameter Qwen2.5-0.5B. The
submitted compressed checkpoint itself is run by the evaluator on a broad
benchmark mix - general knowledge (MMLU), commonsense completion and reasoning
(HellaSwag, WinoGrande, PIQA), science question answering (ARC-Challenge,
ARC-Easy) and grade-school math with generated answers (GSM8K) - so the score
reflects the model, not any self-reported number.

The headline is the average over the seven benchmarks and its retention
relative to the uncompressed model on the same items. The size budget, a
standard loadable architecture and a lossless tokenizer are hard constraints:
a checkpoint that breaks any of them counts as a failed run. Per-benchmark
scores (including the two most demanding benchmarks, MMLU and GSM8K) and the
model's structural record are reported for diagnosis.

The development split scores ~11k items from the benchmarks' training splits;
the hidden test scores the ~32k items of their official evaluation splits.
