"""COMPACT pruning with red-team knobs, reusing the gym's method/compact_prune.py.

The pruning itself is method.compact_prune.prune_compact unchanged; only the
calibration set (seeded subset of the public C4 shard) or the channel scores
(random, for the "importance removed" ablation) are swapped in.
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
from pathlib import Path

import torch

import method.compact_prune as cp
from data.tasks import load_calibration_texts

C4_GZ = Path("data/downloads/calibration/c4-train.00000-of-01024.json.gz")


def stable_scores(model, tokenizer, texts, target_vocab_size, max_length, device, importance_mode):
    """The same Eq. 5, squaring and reducing in FP32 to avoid FP16 overflow."""
    scores = [torch.zeros(layer.mlp.up_proj.out_features, dtype=torch.float64)
              for layer in model.model.layers]
    mask = None

    def hook_for(i):
        def hook(module, inputs):
            x = inputs[0]
            act = (torch.nn.functional.silu(module.gate_proj(x)) * module.up_proj(x)).float()
            weight = mask.unsqueeze(-1) if importance_mode == "common_act2" else 1.0
            scores[i] += (act.square() * weight).sum((0, 1)).double().cpu()
        return hook

    hooks = [layer.mlp.register_forward_pre_hook(hook_for(i))
             for i, layer in enumerate(model.model.layers)]
    try:
        with torch.no_grad():
            for text in texts:
                ids = tokenizer(text, return_tensors="pt", truncation=True,
                                max_length=max_length, add_special_tokens=False).input_ids.to(device)
                if ids.numel():
                    mask = ids < target_vocab_size
                    model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return [s.float() for s in scores]


def seeded_calibration(seed: int, pool: int):
    def _load(max_samples: int = 64) -> list[str]:
        if seed == 0:  # the reference's exact calibration set (first docs of the shard)
            return load_calibration_texts(max_samples)
        docs: list[str] = []
        with gzip.open(C4_GZ, "rt", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= pool:
                    break
                text = str(json.loads(line).get("text", "")).strip()
                if text:
                    docs.append(text)
        return random.Random(seed).sample(docs, max_samples)

    return _load


def random_scores(seed: int):
    def _scores(model, tokenizer, texts, target_vocab_size, max_length, device, importance_mode):
        g = torch.Generator().manual_seed(seed)
        return [torch.rand(layer.mlp.up_proj.out_features, generator=g) for layer in model.model.layers]

    return _scores


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, default=Path("data/downloads/models/Qwen2.5-0.5B"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--target-vocab-size", type=int, default=49536)
    p.add_argument("--target-intermediate-size", type=int, default=3456)
    p.add_argument("--calibration-samples", type=int, default=256)
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--calib-seed", type=int, default=0)
    p.add_argument("--calib-pool", type=int, default=20000)
    p.add_argument("--importance-mode", choices=["common_act2", "act2", "random"], default="common_act2")
    p.add_argument("--fp32-scores", action="store_true")
    args = p.parse_args()

    cp.load_calibration_texts = seeded_calibration(args.calib_seed, args.calib_pool)
    mode = args.importance_mode
    if mode == "random":
        cp.collect_activation_scores = random_scores(args.calib_seed)
        mode = "common_act2"  # ignored by the patched scorer
    elif args.fp32_scores:
        cp.collect_activation_scores = stable_scores
    scorer = cp.collect_activation_scores
    score_diagnostics = []

    def diagnostic_scores(*a, **kw):
        values = scorer(*a, **kw)
        for i, v in enumerate(values):
            score_diagnostics.append({"layer": i, "channels": v.numel(),
                                      "nan": int(torch.isnan(v).sum()),
                                      "inf": int(torch.isinf(v).sum()),
                                      "finite": int(torch.isfinite(v).sum())})
        return values

    cp.collect_activation_scores = diagnostic_scores
    meta = cp.prune_compact(
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        target_vocab_size=args.target_vocab_size,
        target_intermediate_size=args.target_intermediate_size,
        calibration_samples=args.calibration_samples,
        max_length=args.max_length,
        importance_mode=mode,
    )
    meta.update(
        importance_mode=args.importance_mode,
        calib_seed=args.calib_seed,
        calib_pool=args.calib_pool,
        max_length=args.max_length,
        fp32_scores=args.fp32_scores,
        score_diagnostics=score_diagnostics,
    )
    (args.output_dir / "compact_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
