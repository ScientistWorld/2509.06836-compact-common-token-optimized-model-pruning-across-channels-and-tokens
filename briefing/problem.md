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
