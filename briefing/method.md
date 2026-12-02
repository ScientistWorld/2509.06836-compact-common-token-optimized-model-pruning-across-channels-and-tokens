# Paper's Method

## Key Contribution

COMPACT is a training-free structured pruning method for decoder-only language
models. It compresses both vocabulary-facing parameters and FFN intermediate
channels while preserving the standard transformer hidden size, layer count and
attention layout, so the result is an ordinary checkpoint of the same family.

## Approach

Given a model, calibration text, target vocabulary size `V'` and target FFN
intermediate size `I'` (Algorithm 1):

1. Identify the `V - V'` rarest tokens `S`. For BPE tokenizers the paper treats
   the final vocabulary entries (ids `>= V'`) as the rarest.
2. Run calibration text (256 C4 documents) through the dense model and collect
   the FFN intermediate activations `h_i = SiLU(x_i W_gate) * (x_i W_up)`.
3. Score each channel with common act^2 (Eq. 5): `I_k = sum_i w_i h_{i,k}^2`,
   with `w_i = 0` for tokens in `S` and 1 otherwise.
4. In every layer keep the `I'` highest-scoring channels (rows of `gate_proj`
   and `up_proj`, columns of `down_proj`).
5. Remove the embedding / tied LM-head rows of `S` and the tokenizer merges
   that produce removed tokens.

The Qwen2.5-0.5B 35% setting uses `V' = 49,536`, `I' = 3,456` (Table 10),
giving 311,449,472 parameters (36.96% removed; the paper reports 311M /
37.04%).

Implementation in this gym: `method/compact_prune.py` (`scripts/method.sh`).
Activations and the Eq. 5 sums are computed in FP32 (16-bit squaring of
Qwen2.5's large FFN activations overflows and corrupts some channel scores);
pruning only selects rows and columns, so the saved bf16 weights are exactly
the dense weights. `method/kd_recover.py` is an optional recovery stage
(distillation from the dense model on C4), in the spirit of the paper's
Section 4.4; it is not part of the reference.

## Main Claims

Primary claim: combining vocabulary compression with common-token-aware FFN
channel pruning preserves substantially more downstream performance than prior
structured pruning baselines (ShortGPT, LaCo, SliceGPT, 2SSP) on small language
models at high pruning ratios (Table 2), and more than FFN pruning alone
(Table 8).

Constraint claim: the compressed model remains a standard decoder-only
transformer with reduced parameter count, vocabulary size and FFN width.

Secondary claims: common act^2 beats act^2 and |act| (Figure 2); recovery
fine-tuning raises the pruned model further (Table 7); the method is
architecture-agnostic, degrades smoothly with pruning ratio, and saves memory
and latency.

## Reproduced on the gym's hidden test

COMPACT 35.31 average / 70.44% retention (paper 35.3 / 70.4); ShortGPT
baseline 29.07 (paper 29.4); ACT^2 without vocabulary pruning 31.48 (paper
31.6); dense 50.13 (paper 50.2). The |act| comparator scores below COMPACT as in
Figure 2, but plain act^2 at the same `V'`/`I'` scores slightly above it
(+0.44, 95% CI +0.02..+0.85), so the common-token weighting effect of Figure 2
is not reproduced at this setting.
