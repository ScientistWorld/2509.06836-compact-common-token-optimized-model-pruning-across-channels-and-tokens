from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.tasks import MultipleChoiceExample, load_tasks


def _choice_score(model, tokenizer, example: MultipleChoiceExample, choice: str, device: torch.device, max_length: int) -> float:
    prompt_ids = tokenizer(example.prompt, add_special_tokens=False).input_ids if example.prompt else []
    full_text = (example.prompt + " " + choice).strip() if example.prompt else choice
    full_ids = tokenizer(full_text, add_special_tokens=False).input_ids
    if len(full_ids) < 2:
        return float("-inf")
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
    continuation = token_scores[start:]
    return float(continuation.mean().item())


def predict(model_dir: Path, output_path: Path, method_name: str, tasks: list[str], max_examples: int, max_length: int) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=True).to(device)
    model.eval()

    examples = load_tasks(tasks, max_examples=max_examples)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for ex in examples:
            scores = [_choice_score(model, tokenizer, ex, c, device, max_length) for c in ex.choices]
            pred = max(range(len(scores)), key=scores.__getitem__)
            row = {
                "method": method_name,
                "task": ex.task,
                "id": ex.example_id,
                "prediction": pred,
                "answer": ex.answer_index,
                "scores": scores,
            }
            f.write(json.dumps(row) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method-name", required=True)
    parser.add_argument("--tasks", nargs="+", default=["hellaswag", "arc_challenge", "arc_easy", "piqa", "winogrande", "mmlu"])
    parser.add_argument("--max-examples", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=384)
    args = parser.parse_args()
    predict(args.model_dir, args.output, args.method_name, args.tasks, args.max_examples, args.max_length)


if __name__ == "__main__":
    main()
