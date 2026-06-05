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
