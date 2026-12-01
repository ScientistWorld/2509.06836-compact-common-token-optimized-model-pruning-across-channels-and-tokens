"""Optional post-pruning recovery (cf. the paper's Section 4.4 / Table 7).

The paper recovers the 35%-pruned Qwen2.5-0.5B with continued pre-training or
self-data distillation on 900M tokens.  This is a smaller-scale variant of the
same idea: logit distillation from the dense Qwen2.5-0.5B into the pruned
model on public C4 text (documents from ``--doc-offset`` on, disjoint from the
calibration documents).  The architecture and parameter count do not change.
The teacher distribution is restricted to the retained vocabulary (the first V'
ids) and renormalized; the loss is the per-token forward KL.  No benchmark data
is used.  Fixed seed, fixed data order, fixed number of optimizer steps.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.tasks import DENSE_MODEL_DIR, iter_c4_documents

COPY_FILES = ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json"]


def token_stream(tokenizer, doc_offset: int, seq_len: int):
    buf: list[int] = []
    for text in iter_c4_documents(doc_offset):
        buf.extend(tokenizer(text + "\n\n", add_special_tokens=False).input_ids)
        while len(buf) >= seq_len:
            yield buf[:seq_len]
            buf = buf[seq_len:]


def save_checkpoint(student, src_dir: Path, out: Path, meta: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    tied = bool(student.config.tie_word_embeddings)
    state = {k: v.detach().to(torch.bfloat16).contiguous() for k, v in student.state_dict().items()
             if not (tied and k == "lm_head.weight")}
    student.save_pretrained(out, state_dict=state, safe_serialization=True)
    cfg = json.loads((out / "config.json").read_text())
    cfg["torch_dtype"] = "bfloat16"
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    for name in COPY_FILES:
        if (src_dir / name).exists():
            shutil.copy(src_dir / name, out / name)
    (out / "compact_meta.json").write_text(json.dumps(meta, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--student-dir", type=Path, required=True)
    p.add_argument("--teacher-dir", type=Path, default=DENSE_MODEL_DIR)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--save", nargs="+", required=True, help="STEP=OUTPUT_DIR pairs")
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--micro-batch", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--doc-offset", type=int, default=50000)
    args = p.parse_args()
    saves = {int(s.split("=", 1)[0]): Path(s.split("=", 1)[1]) for s in args.save}

    torch.manual_seed(0)
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.student_dir)
    teacher = AutoModelForCausalLM.from_pretrained(args.teacher_dir, torch_dtype=torch.bfloat16).to(device).eval()
    student = AutoModelForCausalLM.from_pretrained(args.student_dir, torch_dtype=torch.float32).to(device)
    student.config.use_cache = False
    student.train()
    vocab = student.get_input_embeddings().weight.shape[0]
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)

    def lr_at(step: int) -> float:
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        frac = (step - args.warmup) / max(args.steps - args.warmup, 1)
        return args.lr * (args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))

    stream = token_stream(tok, args.doc_offset, args.seq_len)
    meta_src = json.loads((args.student_dir / "compact_meta.json").read_text()) if (args.student_dir / "compact_meta.json").exists() else {}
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
        if step % 100 == 0 or step + 1 == args.steps:
            print(json.dumps({"step": step + 1, "kl": round(step_loss, 4), "grad_norm": round(float(gnorm), 3),
                              "lr": lr_at(step), "elapsed_s": round(time.time() - started, 1)}), flush=True)
        if step + 1 in saves:
            meta = dict(meta_src)
            meta.update(recovery="kd_from_dense_on_c4", kd_steps=step + 1,
                        kd_tokens=(step + 1) * args.micro_batch * args.grad_accum * args.seq_len,
                        kd_lr=args.lr, kd_seconds=time.time() - started)
            save_checkpoint(student, args.student_dir, saves[step + 1], meta)
            print(f"saved {saves[step + 1]}", flush=True)


if __name__ == "__main__":
    main()
