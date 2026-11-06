# COMPACT: Common-token Optimized Model Pruning Across Channels and Tokens

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2509.06836"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2509.06836-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2509.06836](https://arxiv.org/abs/2509.06836) |
|:---|:---|
| **Domain** | Language Model Compression / Structured Pruning |
| **TL;DR** | COMPACT compresses language models by jointly pruning rare |

## Summary

The paper studies how to reduce memory and serving cost for language models,
with special attention to small models where conventional pruning methods often
collapse. COMPACT targets two parameter groups: vocabulary-facing embedding/LM
head rows and FFN intermediate channels. The runnable reproduction reports
downstream accuracy on the paper's six multiple-choice benchmarks while also
tracking whether the model actually meets the intended compression budget.

## Problem

Can a pretrained small language model be structurally compressed by about one
third while preserving useful downstream task performance and remaining easy to
serve with standard decoder-only transformer tooling?

The benchmark focuses on Qwen2.5-0.5B at the roughly 35% compression setting.
The scientific problem is not only to maximize benchmark accuracy after
compression, but to do so under a concrete model-size budget and with a
well-defined compressed vocabulary and feed-forward width.

## The paper's method

COMPACT is a training-free structured pruning method for decoder-only language
models. It compresses both vocabulary-facing parameters and FFN intermediate
channels while preserving the standard transformer hidden size, layer count,
and attention layout.

## Key results of the paper

- On Qwen2.5-0.5B at the core 35% setting, COMPACT reports 311M parameters,
- The same setting reduces vocabulary size from 151,936 to 49,536 and FFN
- On small models, COMPACT reports higher average task performance than

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-sol-xhigh` | +98.7 |
| `gpt-5.6-terra-xhigh` | +1.1 |
| `gpt-5.5-xhigh` | -12.2 |
| `gpt-5.6-luna-xhigh` | -79.6 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2509.06836 --mode innovate --agent claude-code
sw evaluate 2509.06836
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

