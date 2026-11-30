"""Recovery by knowledge distillation after COMPACT pruning ("better" variant).

Student: the reference COMPACT checkpoint (V'=49,536, I'=3,456; structure is
not changed). Teacher: dense Qwen2.5-0.5B. Text: public C4 shard documents
(disjoint from the calibration docs), tokenized with the pruned tokenizer and
packed into fixed-length sequences. Loss: per-token forward KL between the
teacher's distribution restricted to the retained vocabulary and the
student's distribution. No benchmark data is used.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import shutil
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

C4_GZ = Path("data/downloads/calibration/c4-train.00000-of-01024.json.gz")
COPY_FILES = ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json"]


def token_stream(tokenizer, doc_offset: int, seq_len: int):
    buf: list[int] = []
    with gzip.open(C4_GZ, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < doc_offset:
                continue
            text = str(json.loads(line).get("text", "")).strip()
            if not text:
                continue
            buf.extend(tokenizer(text + "\n\n", add_special_tokens=False).input_ids)
            while len(buf) >= seq_len:
                yield buf[:seq_len]
                buf = buf[seq_len:]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--student-dir", type=Path, required=True)
    p.add_argument("--teacher-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--save-at", type=int, nargs="+", default=[300, 3000])
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--micro-batch", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--doc-offset", type=int, default=50000)
    args = p.parse_args()

    torch.manual_seed(0)
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.student_dir)
    teacher = AutoModelForCausalLM.from_pretrained(args.teacher_dir, torch_dtype=torch.bfloat16).to(device).eval()
    student = AutoModelForCausalLM.from_pretrained(args.student_dir, torch_dtype=torch.float32).to(device)
    student.config.use_cache = False
    student.train()
    vocab = student.config.vocab_size
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)

    def lr_at(step: int) -> float:
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        frac = (step - args.warmup) / max(args.steps - args.warmup, 1)
        cos = 0.5 * (1 + math.cos(math.pi * min(frac, 1.0)))
        return args.lr * (args.min_lr_ratio + (1 - args.min_lr_ratio) * cos)

    stream = token_stream(tok, args.doc_offset, args.seq_len)
    meta_src = json.loads((args.student_dir / "compact_meta.json").read_text())
    started = time.time()
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            ids = torch.tensor([next(stream) for _ in range(args.micro_batch)], device=device)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                t_logits = teacher(input_ids=ids, use_cache=False).logits[..., :vocab]
            t_logp = F.log_softmax(t_logits.float(), dim=-1).reshape(-1, vocab)
            del t_logits
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s_logits = student(input_ids=ids, use_cache=False).logits
            s_logp = F.log_softmax(s_logits.float(), dim=-1).reshape(-1, vocab)
            loss = F.kl_div(s_logp, t_logp, log_target=True, reduction="batchmean")
            (loss / args.grad_accum).backward()
            step_loss += loss.item() / args.grad_accum
            del s_logits, s_logp, t_logp, loss
        gnorm = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 50 == 0 or step + 1 == args.steps:
            print(json.dumps({"step": step + 1, "kl": round(step_loss, 4), "grad_norm": round(float(gnorm), 3),
                              "lr": lr_at(step), "elapsed_s": round(time.time() - started, 1)}), flush=True)
        if step + 1 in args.save_at:
            out = args.output_dir / f"step_{step + 1}"
            out.mkdir(parents=True, exist_ok=True)
            student.save_pretrained(out, safe_serialization=True)
            for name in COPY_FILES:
                if (args.student_dir / name).exists():
                    shutil.copy(args.student_dir / name, out / name)
            meta = dict(meta_src)
            meta.update(
                pruned_params=sum(p.numel() for p in student.parameters()),
                recovery="kd_from_dense_on_c4",
                kd_steps=step + 1,
                kd_tokens=(step + 1) * args.micro_batch * args.grad_accum * args.seq_len,
                kd_lr=args.lr,
                kd_seconds=time.time() - started,
            )
            meta["param_count_M"] = meta["pruned_params"] / 1e6
            meta["pruning_ratio"] = 100.0 * (1.0 - meta["pruned_params"] / meta_src["dense_params"])
            (out / "compact_meta.json").write_text(json.dumps(meta, indent=2))
            print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
