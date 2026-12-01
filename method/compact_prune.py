"""COMPACT: joint rare-vocabulary pruning and common-token-weighted FFN pruning.

Algorithm 1 of Kwek & Yin (2025), for a Qwen2-style decoder:

1. ``S`` = the ``V - V'`` rarest tokens.  For a BPE vocabulary these are the last
   ids (merges are learned in frequency order), i.e. every id ``>= V'``.
2. Run the dense model on calibration text and collect the FFN intermediate
   activations ``h_i = SiLU(x_i W_gate) * (x_i W_up)``.
3. Score each channel with common act^2 (Eq. 5):
   ``I_k = sum_i w_i * h_{i,k}^2`` with ``w_i = 0`` if token ``x_i`` is in ``S``.
4. In every layer keep the ``I'`` highest-scoring channels: rows of ``gate_proj``
   and ``up_proj`` and the matching columns of ``down_proj``.
5. Remove the embedding / (tied) LM-head rows of ``S`` and the tokenizer merges
   that produce removed tokens.

The activations and the sum of Eq. 5 are computed in FP32 (accumulated in
FP64): squaring Qwen2.5's large FFN activations in 16-bit overflows and turns
some channel scores into inf/NaN, which is not the paper's criterion.  The
pruned model is saved in the dense model's bf16 dtype; pruning only selects
rows/columns, so every kept weight is bit-identical to the dense weight.

``--importance-mode`` also exposes the comparators of the paper's ablation
(Figure 2 / Table 8): ``act2`` (Eq. 4, all tokens weighted equally) and
``abs_act`` (summed absolute activations), plus ``random`` channel scores.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.tasks import DENSE_MODEL_DIR, load_calibration_texts

IMPORTANCE_MODES = ("common_act2", "act2", "abs_act", "random")
TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json"]


def _replace_linear(linear: nn.Linear, out_idx: torch.Tensor | None = None, in_idx: torch.Tensor | None = None) -> nn.Linear:
    weight = linear.weight.data
    if out_idx is not None:
        weight = weight.index_select(0, out_idx.to(weight.device))
    if in_idx is not None:
        weight = weight.index_select(1, in_idx.to(weight.device))
    new = nn.Linear(weight.shape[1], weight.shape[0], bias=linear.bias is not None, device=weight.device, dtype=weight.dtype)
    new.weight.data.copy_(weight)
    if linear.bias is not None:
        bias = linear.bias.data
        if out_idx is not None:
            bias = bias.index_select(0, out_idx.to(bias.device))
        new.bias.data.copy_(bias)
    return new


def _prune_tokenizer(tokenizer_dir: Path, out_dir: Path, target_vocab_size: int) -> None:
    """Drop vocabulary entries >= V' and every merge whose parts or result were dropped."""
    data = json.loads((tokenizer_dir / "tokenizer.json").read_text(encoding="utf-8"))
    model = data.get("model", {})
    keep_vocab = {tok: idx for tok, idx in model.get("vocab", {}).items() if int(idx) < target_vocab_size}
    keep_tokens = set(keep_vocab)
    model["vocab"] = keep_vocab
    filtered = []
    for merge in model.get("merges", []):
        parts = merge.split() if isinstance(merge, str) else merge
        if len(parts) != 2:
            continue
        if parts[0] in keep_tokens and parts[1] in keep_tokens and parts[0] + parts[1] in keep_tokens:
            filtered.append(merge)
    model["merges"] = filtered
    data["added_tokens"] = [t for t in data.get("added_tokens", []) if int(t.get("id", target_vocab_size)) < target_vocab_size]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tokenizer.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    for name in ["tokenizer_config.json", "vocab.json", "merges.txt"]:
        src = tokenizer_dir / name
        if not src.exists():
            continue
        dst = out_dir / name
        if name == "vocab.json":
            dst.write_text(json.dumps(keep_vocab, ensure_ascii=False), encoding="utf-8")
        elif name == "merges.txt":
            lines = ["#version: 0.2"] + [m if isinstance(m, str) else " ".join(m) for m in filtered]
            dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
        else:
            dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")


def collect_importance(model, tokenizer, texts: list[str], target_vocab_size: int, max_length: int, device: torch.device,
                       importance_mode: str, seed: int = 0) -> tuple[list[torch.Tensor], int]:
    """Per-layer channel importance.  Returns (scores, number of non-finite scores)."""
    layers = model.model.layers
    if importance_mode == "random":
        gen = torch.Generator().manual_seed(seed)
        return [torch.rand(layer.mlp.up_proj.out_features, generator=gen, dtype=torch.float64) for layer in layers], 0

    scores = [torch.zeros(layer.mlp.up_proj.out_features, dtype=torch.float64, device=device) for layer in layers]
    state: dict[str, torch.Tensor | None] = {"weight": None}

    def make_hook(layer_idx: int):
        def hook(module, inputs):
            x = inputs[0].float()
            act = F.silu(F.linear(x, module.gate_proj.weight.float())) * F.linear(x, module.up_proj.weight.float())
            if importance_mode == "abs_act":
                contrib = act.abs()
            else:
                contrib = act.square()
            if importance_mode == "common_act2":
                contrib = contrib * state["weight"]
            scores[layer_idx] += contrib.sum(dim=(0, 1), dtype=torch.float64)
        return hook

    hooks = [layer.mlp.register_forward_pre_hook(make_hook(i)) for i, layer in enumerate(layers)]
    try:
        with torch.no_grad():
            for text in texts:
                ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length, add_special_tokens=False)["input_ids"].to(device)
                if ids.numel() == 0:
                    continue
                # w_i = 0 for tokens scheduled for removal (ids >= V'), 1 otherwise (Eq. 5)
                state["weight"] = (ids < target_vocab_size).unsqueeze(-1).float()
                model(input_ids=ids, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    nonfinite = int(sum((~torch.isfinite(s)).sum().item() for s in scores))
    return [s.cpu() for s in scores], nonfinite


def prune_compact(model_dir: Path, output_dir: Path, target_vocab_size: int, target_intermediate_size: int,
                  calibration_samples: int = 256, max_length: int = 128, importance_mode: str = "common_act2",
                  calibration_seed: int | None = None, random_seed: int = 0, texts: list[str] | None = None) -> dict:
    if importance_mode not in IMPORTANCE_MODES:
        raise ValueError(f"unknown importance mode {importance_mode}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32, low_cpu_mem_usage=True).to(device)
    model.eval()
    save_dtype = torch.bfloat16
    dense_params = sum(p.numel() for p in model.parameters())
    dense_vocab = model.get_input_embeddings().weight.shape[0]
    dense_intermediate = model.config.intermediate_size
    if not (0 < target_vocab_size <= dense_vocab and 0 < target_intermediate_size <= dense_intermediate):
        raise ValueError("targets must not exceed the dense sizes")

    if texts is None:
        texts = load_calibration_texts(calibration_samples, seed=calibration_seed)
    started = time.time()
    nonfinite = 0
    if target_intermediate_size < dense_intermediate:
        scores, nonfinite = collect_importance(model, tokenizer, texts, target_vocab_size, max_length, device, importance_mode, random_seed)
        with torch.no_grad():
            for layer, layer_scores in zip(model.model.layers, scores):
                keep = torch.topk(layer_scores, k=target_intermediate_size, largest=True).indices.sort().values
                layer.mlp.gate_proj = _replace_linear(layer.mlp.gate_proj, out_idx=keep)
                layer.mlp.up_proj = _replace_linear(layer.mlp.up_proj, out_idx=keep)
                layer.mlp.down_proj = _replace_linear(layer.mlp.down_proj, in_idx=keep)
        model.config.intermediate_size = target_intermediate_size

    if target_vocab_size < dense_vocab:
        with torch.no_grad():
            keep_vocab = torch.arange(target_vocab_size, device=device)
            embed_weight = model.model.embed_tokens.weight.data.index_select(0, keep_vocab).clone()
            tied = bool(getattr(model.config, "tie_word_embeddings", False))
            lm_head = None if tied else _replace_linear(model.lm_head, out_idx=keep_vocab)
            model.model.embed_tokens = nn.Embedding(target_vocab_size, model.config.hidden_size, device=device, dtype=embed_weight.dtype)
            model.model.embed_tokens.weight.data.copy_(embed_weight)
            if tied:
                model.lm_head = nn.Linear(model.config.hidden_size, target_vocab_size, bias=False, device=device, dtype=embed_weight.dtype)
                model.tie_weights()
            else:
                model.lm_head = lm_head
        model.config.vocab_size = target_vocab_size
        for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
            value = getattr(model.generation_config, key, None)
            if isinstance(value, int) and value >= target_vocab_size:
                setattr(model.generation_config, key, None)
            if isinstance(getattr(model.config, key, None), int) and getattr(model.config, key) >= target_vocab_size:
                setattr(model.config, key, None)

    pruning_seconds = time.time() - started
    model.to(save_dtype)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir, safe_serialization=True, max_shard_size="4GB")
    if target_vocab_size < dense_vocab:
        _prune_tokenizer(model_dir, output_dir, target_vocab_size)
    else:
        for name in TOKENIZER_FILES:
            if (model_dir / name).exists() and not (output_dir / name).exists():
                shutil.copy(model_dir / name, output_dir / name)
    pruned_params = sum(p.numel() for p in model.parameters())
    meta = {
        "note": "informational only; the evaluator measures the checkpoint itself",
        "dense_params": dense_params,
        "pruned_params": pruned_params,
        "pruning_ratio_pct": 100.0 * (1.0 - pruned_params / dense_params),
        "vocab_size": target_vocab_size,
        "intermediate_size": target_intermediate_size,
        "importance_mode": importance_mode,
        "calibration_samples": len(texts),
        "calibration_max_length": max_length,
        "calibration_seed": calibration_seed,
        "nonfinite_importance_scores": nonfinite,
        "pruning_seconds": pruning_seconds,
    }
    (output_dir / "compact_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, default=DENSE_MODEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("submissions/compact_qwen25_05b_35pct"))
    parser.add_argument("--target-vocab-size", type=int, default=49536)
    parser.add_argument("--target-intermediate-size", type=int, default=3456)
    parser.add_argument("--calibration-samples", type=int, default=256)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--calibration-seed", type=int, default=None,
                        help="default: the first N documents of the C4 shard; an integer samples N of the first 20,000")
    parser.add_argument("--importance-mode", choices=IMPORTANCE_MODES, default="common_act2")
    parser.add_argument("--random-seed", type=int, default=0)
    args = parser.parse_args()
    meta = prune_compact(args.model_dir, args.output_dir, args.target_vocab_size, args.target_intermediate_size,
                         args.calibration_samples, args.max_length, args.importance_mode, args.calibration_seed, args.random_seed)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
