"""ShortGPT depth-pruning baseline (one of the paper's Table 2 baselines).

Block Influence BI_i = 1 - E_t[cos(x_i,t, y_i,t)] between each decoder layer's
input and output hidden states on calibration text; the layers with the lowest
BI are removed. On Qwen2.5-0.5B removing 12 of 24 layers gives the paper's
36.23% pruning ratio. Vocabulary and FFN width stay dense.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.tasks import load_calibration_texts


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, default=Path("data/downloads/models/Qwen2.5-0.5B"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--remove-layers", type=int, default=12)
    p.add_argument("--calibration-samples", type=int, default=256)
    p.add_argument("--max-length", type=int, default=128)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, torch_dtype=dtype, low_cpu_mem_usage=True,
                                                 trust_remote_code=True).to(device)
    model.eval()
    dense_params = sum(p.numel() for p in model.parameters())
    layers = model.model.layers
    bi_sum = torch.zeros(len(layers), dtype=torch.float64)
    n_tokens = 0

    def make_hook(i):
        def hook(module, h_args, h_kwargs, output):
            x_in = h_args[0] if h_args else h_kwargs["hidden_states"]
            x_out = output[0] if isinstance(output, tuple) else output
            cos = F.cosine_similarity(x_in.float(), x_out.float(), dim=-1)
            bi_sum[i] += (1.0 - cos).sum().double().cpu()
        return hook

    hooks = [layer.register_forward_hook(make_hook(i), with_kwargs=True) for i, layer in enumerate(layers)]
    with torch.no_grad():
        for text in load_calibration_texts(args.calibration_samples):
            ids = tok(text, return_tensors="pt", truncation=True, max_length=args.max_length,
                      add_special_tokens=False).input_ids.to(device)
            if ids.numel() == 0:
                continue
            model(input_ids=ids, use_cache=False)
            n_tokens += ids.numel()
    for h in hooks:
        h.remove()
    bi = (bi_sum / max(n_tokens, 1)).tolist()
    drop = sorted(sorted(range(len(bi)), key=lambda i: bi[i])[: args.remove_layers])
    keep = [i for i in range(len(layers)) if i not in drop]
    model.model.layers = nn.ModuleList([layers[i] for i in keep])
    for new_idx, layer in enumerate(model.model.layers):
        layer.self_attn.layer_idx = new_idx
    model.config.num_hidden_layers = len(keep)
    model.config.max_window_layers = len(keep)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir, safe_serialization=True)
    tok.save_pretrained(args.output_dir)
    pruned_params = sum(p.numel() for p in model.parameters())
    meta = {
        "dense_params": dense_params,
        "pruned_params": pruned_params,
        "param_count_M": pruned_params / 1e6,
        "pruning_ratio": 100.0 * (1.0 - pruned_params / dense_params),
        "target_vocab_size": model.config.vocab_size,
        "target_intermediate_size": model.config.intermediate_size,
        "removed_layers": drop,
        "block_influence": bi,
        "method": "shortgpt",
    }
    (args.output_dir / "compact_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
