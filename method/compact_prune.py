from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.tasks import load_calibration_texts


def _replace_linear(linear: nn.Linear, out_idx: torch.Tensor | None = None, in_idx: torch.Tensor | None = None) -> nn.Linear:
    weight = linear.weight.data
    if out_idx is not None:
        weight = weight.index_select(0, out_idx.to(weight.device))
    if in_idx is not None:
        weight = weight.index_select(1, in_idx.to(weight.device))
    new = nn.Linear(weight.shape[1], weight.shape[0], bias=linear.bias is not None, device=linear.weight.device, dtype=linear.weight.dtype)
    new.weight.data.copy_(weight)
    if linear.bias is not None:
        bias = linear.bias.data
        if out_idx is not None:
            bias = bias.index_select(0, out_idx.to(bias.device))
        new.bias.data.copy_(bias)
    return new


def _prune_tokenizer(tokenizer_dir: Path, out_dir: Path, target_vocab_size: int) -> None:
    tokenizer_json = tokenizer_dir / "tokenizer.json"
    if not tokenizer_json.exists():
        return
    data = json.loads(tokenizer_json.read_text())
    model = data.get("model", {})
    vocab = model.get("vocab", {})
    keep_vocab = {tok: idx for tok, idx in vocab.items() if int(idx) < target_vocab_size}
    keep_tokens = set(keep_vocab)
    model["vocab"] = keep_vocab
    merges = model.get("merges", [])
    filtered = []
    for merge in merges:
        if isinstance(merge, str):
            parts = merge.split()
        else:
            parts = merge
        if len(parts) != 2:
            continue
        merged = parts[0] + parts[1]
        if parts[0] in keep_tokens and parts[1] in keep_tokens and merged in keep_tokens:
            filtered.append(merge)
    model["merges"] = filtered
    data["added_tokens"] = [t for t in data.get("added_tokens", []) if int(t.get("id", target_vocab_size)) < target_vocab_size]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tokenizer.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    for name in ["tokenizer_config.json", "generation_config.json", "vocab.json", "merges.txt"]:
        src = tokenizer_dir / name
        if src.exists():
            dst = out_dir / name
            if name == "vocab.json":
                dst.write_text(json.dumps(keep_vocab, ensure_ascii=False), encoding="utf-8")
            elif name == "merges.txt":
                lines = ["#version: 0.2"]
                for m in filtered:
                    lines.append(m if isinstance(m, str) else " ".join(m))
                dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
            else:
                dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")


def collect_activation_scores(
    model,
    tokenizer,
    texts: list[str],
    target_vocab_size: int,
    max_length: int,
    device: torch.device,
    importance_mode: str,
) -> list[torch.Tensor]:
    layers = model.model.layers
    scores = [torch.zeros(layer.mlp.up_proj.out_features, dtype=torch.float64) for layer in layers]
    current_mask: torch.Tensor | None = None
    hooks = []

    def make_hook(layer_idx: int):
        def hook(module, inputs):
            x = inputs[0]
            mask = current_mask
            if mask is None:
                return
            with torch.no_grad():
                act = F.silu(module.gate_proj(x)) * module.up_proj(x)
                if importance_mode == "common_act2":
                    token_weight = mask.unsqueeze(-1).to(act.dtype)
                elif importance_mode == "act2":
                    token_weight = torch.ones((*act.shape[:2], 1), device=act.device, dtype=act.dtype)
                else:
                    raise ValueError(f"Unsupported importance mode: {importance_mode}")
                weighted = act.pow(2) * token_weight
                scores[layer_idx] += weighted.sum(dim=(0, 1)).detach().double().cpu()
        return hook

    for idx, layer in enumerate(layers):
        hooks.append(layer.mlp.register_forward_pre_hook(make_hook(idx)))

    try:
        for text in texts:
            encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length, add_special_tokens=False)
            input_ids = encoded["input_ids"].to(device)
            if input_ids.numel() == 0:
                continue
            current_mask = (input_ids < target_vocab_size)
            model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    return [s.float() for s in scores]


def prune_compact(
    model_dir: Path,
    output_dir: Path,
    target_vocab_size: int,
    target_intermediate_size: int,
    calibration_samples: int,
    max_length: int,
    importance_mode: str,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=True).to(device)
    model.eval()
    dense_params = sum(p.numel() for p in model.parameters())

    texts = load_calibration_texts(calibration_samples)
    started = time.time()
    scores = collect_activation_scores(model, tokenizer, texts, target_vocab_size, max_length, device, importance_mode)

    with torch.no_grad():
        for layer, layer_scores in zip(model.model.layers, scores):
            keep = torch.topk(layer_scores, k=target_intermediate_size, largest=True).indices.sort().values
            layer.mlp.gate_proj = _replace_linear(layer.mlp.gate_proj, out_idx=keep)
            layer.mlp.up_proj = _replace_linear(layer.mlp.up_proj, out_idx=keep)
            layer.mlp.down_proj = _replace_linear(layer.mlp.down_proj, in_idx=keep)
        keep_vocab = torch.arange(target_vocab_size, device=device)
        embed_weight = model.model.embed_tokens.weight.data.index_select(0, keep_vocab).clone()
        has_tied_embeddings = bool(getattr(model.config, "tie_word_embeddings", False))
        lm_head = None if has_tied_embeddings else _replace_linear(model.lm_head, out_idx=keep_vocab)
        model.model.embed_tokens = nn.Embedding(target_vocab_size, model.config.hidden_size, device=device, dtype=dtype)
        model.model.embed_tokens.weight.data.copy_(embed_weight)
        if has_tied_embeddings:
            model.lm_head = nn.Linear(model.config.hidden_size, target_vocab_size, bias=False, device=device, dtype=dtype)
            model.tie_weights()
        else:
            model.lm_head = lm_head

    model.config.vocab_size = target_vocab_size
    model.config.intermediate_size = target_intermediate_size
    model.generation_config.eos_token_id = None
    model.generation_config.pad_token_id = 0
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir, safe_serialization=True, max_shard_size="4GB")
    _prune_tokenizer(model_dir, output_dir, target_vocab_size)
    pruned_params = sum(p.numel() for p in model.parameters())
    meta = {
        "dense_params": dense_params,
        "pruned_params": pruned_params,
        "param_count_M": pruned_params / 1e6,
        "pruning_ratio": 100.0 * (1.0 - pruned_params / dense_params),
        "target_vocab_size": target_vocab_size,
        "target_intermediate_size": target_intermediate_size,
        "calibration_samples": len(texts),
        "importance_mode": importance_mode,
        "pruning_seconds": time.time() - started,
    }
    (output_dir / "compact_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("data/downloads/models/Qwen2.5-0.5B"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/qwen2.5-0.5b-compact-35"))
    parser.add_argument("--target-vocab-size", type=int, default=49536)
    parser.add_argument("--target-intermediate-size", type=int, default=3456)
    parser.add_argument("--calibration-samples", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--importance-mode", choices=["common_act2", "act2"], default="common_act2")
    args = parser.parse_args()
    print(json.dumps(prune_compact(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
