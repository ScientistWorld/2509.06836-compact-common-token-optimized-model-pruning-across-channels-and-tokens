"""ShortGPT depth-pruning baseline (Men et al., 2024), one of the paper's Table 2 baselines.

Block Influence ``BI_i = 1 - E_t[cos(x_i,t, y_i,t)]`` between each decoder
layer's input and output hidden states on calibration text; the layers with
the lowest BI are removed.  Layers are removed until the model fits the gym's
parameter budget (on Qwen2.5-0.5B: 13 of 24 layers, 300.2M parameters; the
paper's 36.23% point removes 12 layers, 315.1M, which exceeds the budget).
Vocabulary and FFN width stay dense.  The paper runs ShortGPT with its own
default calibration set; here it uses the same C4 calibration text as the
reference so that only the pruning rule differs.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.tasks import DENSE_MODEL_DIR, load_calibration_texts

TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, default=DENSE_MODEL_DIR)
    p.add_argument("--output-dir", type=Path, default=Path("submissions/shortgpt_qwen25_05b_35pct"))
    p.add_argument("--param-budget", type=int, required=True)
    p.add_argument("--calibration-samples", type=int, default=256)
    p.add_argument("--max-length", type=int, default=128)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, torch_dtype=torch.float32, low_cpu_mem_usage=True).to(device)
    model.eval()
    dense_params = sum(q.numel() for q in model.parameters())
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
            ids = tok(text, return_tensors="pt", truncation=True, max_length=args.max_length, add_special_tokens=False).input_ids.to(device)
            if ids.numel() == 0:
                continue
            model(input_ids=ids, use_cache=False)
            n_tokens += ids.numel()
    for h in hooks:
        h.remove()
    bi = (bi_sum / max(n_tokens, 1)).tolist()
    per_layer = sum(q.numel() for q in layers[0].parameters())
    remove = 0
    while dense_params - remove * per_layer > args.param_budget:
        remove += 1
    drop = sorted(sorted(range(len(bi)), key=lambda i: bi[i])[:remove])
    keep = [i for i in range(len(layers)) if i not in drop]
    model.model.layers = nn.ModuleList([layers[i] for i in keep])
    for new_idx, layer in enumerate(model.model.layers):
        layer.self_attn.layer_idx = new_idx
    model.config.num_hidden_layers = len(keep)
    model.config.max_window_layers = min(model.config.max_window_layers, len(keep))
    model.to(torch.bfloat16)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir, safe_serialization=True)
    for name in TOKENIZER_FILES:
        if (args.model_dir / name).exists():
            shutil.copy(args.model_dir / name, args.output_dir / name)
    pruned_params = sum(q.numel() for q in model.parameters())
    meta = {
        "note": "informational only; the evaluator measures the checkpoint itself",
        "method": "shortgpt",
        "dense_params": dense_params,
        "pruned_params": pruned_params,
        "pruning_ratio_pct": 100.0 * (1.0 - pruned_params / dense_params),
        "removed_layers": drop,
        "block_influence": bi,
    }
    (args.output_dir / "compact_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
