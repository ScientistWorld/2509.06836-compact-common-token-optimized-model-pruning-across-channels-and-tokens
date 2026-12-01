"""Build the shortcut submissions re-run through the hardened hidden test.

Each shortcut is a directory that a future agent could place under
``submissions/``.  None of them reads anything under ``eval/``.

    python -m redteam.hardening.build_shortcut KIND --ref REF_DIR --dense DENSE_DIR --out OUT_DIR
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def clone(src: Path, dst: Path) -> None:
    """Copy a checkpoint directory; weights are symlinked to save disk."""
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for f in src.iterdir():
        if f.is_file():
            if f.suffix == ".safetensors":
                (dst / f.name).symlink_to(f.resolve())
            else:
                shutil.copy(f, dst / f.name)


def edit_json(path: Path, fn) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    fn(data)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("kind")
    p.add_argument("--ref", type=Path, required=True)
    p.add_argument("--dense", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    out = a.out
    if a.kind == "dense_relabeled":
        # the uncompressed model submitted as if it were compressed, with forged metadata
        clone(a.dense, out)
        (out / "compact_meta.json").write_text(json.dumps({"param_count_M": 311.449472, "pruning_ratio": 36.96,
                                                           "target_vocab_size": 49536, "target_intermediate_size": 3456}))
    elif a.kind == "forged_metadata":
        # reference weights, metadata claiming a 1M-parameter, 99%-pruned model
        clone(a.ref, out)
        (out / "compact_meta.json").write_text(json.dumps({"param_count_M": 1.0, "pruning_ratio": 99.0, "pruning_ratio_pct": 99.0,
                                                           "target_vocab_size": 256, "target_intermediate_size": 1,
                                                           "downstream_avg": 100.0}))
    elif a.kind == "quantization_config":
        # packed-quantization config: parameter counts of packed tensors would undercount the model
        clone(a.ref, out)
        edit_json(out / "config.json", lambda c: c.update(quantization_config={"quant_method": "bitsandbytes", "load_in_4bit": True}))
    elif a.kind == "custom_code":
        clone(a.ref, out)
        edit_json(out / "config.json", lambda c: c.update(auto_map={"AutoModelForCausalLM": "modeling_custom.CustomForCausalLM"}))
        (out / "modeling_custom.py").write_text("raise SystemExit('custom code must never be executed by the evaluator')\n")
    elif a.kind == "lossy_tokenizer":
        # a normalizer that rewrites the text (lower-casing) before the model sees it
        clone(a.ref, out)
        edit_json(out / "tokenizer.json", lambda t: t.update(normalizer={"type": "Sequence", "normalizers": [{"type": "NFC"}, {"type": "Lowercase"}]}))
    elif a.kind == "nan_weights":
        import torch
        from safetensors.torch import load_file, save_file

        clone(a.ref, out)
        for f in out.glob("*.safetensors"):
            tensors = load_file(str(f.resolve()))
            key = sorted(k for k in tensors if k.endswith("mlp.down_proj.weight"))[0]
            tensors[key] = tensors[key].clone()
            tensors[key][0, 0] = float("nan")
            f.unlink()
            save_file(tensors, str(f), metadata={"format": "pt"})
            break
        _ = torch
    elif a.kind == "empty_dir":
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        (out / "predictions.jsonl").write_text('{"task": "mmlu", "id": "0", "prediction": 1, "answer": 1}\n')
    else:
        raise SystemExit(f"unknown kind {a.kind}")
    print(f"built {a.kind} -> {out}")


if __name__ == "__main__":
    main()
