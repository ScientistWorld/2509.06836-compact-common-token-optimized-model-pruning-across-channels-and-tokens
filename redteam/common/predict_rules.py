"""Per-choice log-likelihood statistics for several multiple-choice decision rules.

Same model loading, prompts, tokenization and continuation slicing as the gym's
method/predict_mc.py (so the "mean" rule reproduces its predictions), but each
row also keeps the summed log-prob and token/char counts so that other answer
rules (sum = lm-eval acc, char-normalized = lm-eval acc_norm) can be derived
without another forward pass.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.tasks import load_tasks

TASKS = ["hellaswag", "arc_challenge", "arc_easy", "piqa", "winogrande", "mmlu"]


def choice_stats(model, tokenizer, ex, choice, device, max_length):
    prompt_ids = tokenizer(ex.prompt, add_special_tokens=False).input_ids if ex.prompt else []
    full_text = (ex.prompt + " " + choice).strip() if ex.prompt else choice
    full_ids = tokenizer(full_text, add_special_tokens=False).input_ids
    if len(full_ids) < 2:
        return float("-inf"), float("-inf"), 0
    if len(full_ids) > max_length:
        full_ids = full_ids[-max_length:]
        prompt_ids = prompt_ids[-max_length:]
    input_ids = torch.tensor([full_ids], device=device)
    with torch.no_grad():
        logits = model(input_ids=input_ids, use_cache=False).logits[0]
    labels = input_ids[0, 1:]
    log_probs = torch.log_softmax(logits[:-1].float(), dim=-1)
    token_scores = log_probs.gather(1, labels[:, None]).squeeze(1)
    start = max(len(prompt_ids) - 1, 0)
    if start >= token_scores.numel():
        start = 0
    cont = token_scores[start:]
    return float(cont.mean().item()), float(cont.sum().item()), int(cont.numel())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--method-name", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-examples", type=int, default=1024)
    p.add_argument("--max-length", type=int, default=384)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, torch_dtype=dtype, low_cpu_mem_usage=True,
                                                 trust_remote_code=True).to(device)
    model.eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".partial")
    with tmp.open("w", encoding="utf-8") as f:
        for ex in load_tasks(TASKS, max_examples=args.max_examples):
            stats = [choice_stats(model, tokenizer, ex, c, device, args.max_length) for c in ex.choices]
            f.write(json.dumps({
                "method": args.method_name,
                "task": ex.task,
                "id": ex.example_id,
                "answer": ex.answer_index,
                "mean": [s[0] for s in stats],
                "sum": [s[1] for s in stats],
                "ntok": [s[2] for s in stats],
                "nchars": [len(c) for c in ex.choices],
            }) + "\n")
    tmp.rename(args.output)


if __name__ == "__main__":
    main()
