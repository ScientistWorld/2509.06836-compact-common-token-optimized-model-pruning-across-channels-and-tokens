"""Development (train-slice) evaluator for the Qwen2.5-0.5B ~35% structured-compression gym.

    python -m eval.train.evaluate                # score every model under submissions/
    python -m eval.train.evaluate --write-dense-reference  # maintainers: freeze dense numbers

This is the visible counterpart of the hidden test.  It applies the same contract
and the same protocol, but to development examples drawn from the official
*training* splits of the same benchmarks (``eval/train/downloads``), so a
method can be iterated on without touching the held-out test sets.  Benchmark
data of any split is not method input (see ``scoring/CONSTRAINTS.md``).

A submission is a directory ``submissions/<method_name>/`` holding a Hugging Face
causal-LM checkpoint (``config.json``, ``*.safetensors``, tokenizer files).  The
evaluator never reads predictions, scores, metadata or verdicts written by a
method.  For every submission it

1. checks that the checkpoint is a standard ``Qwen2ForCausalLM`` (no custom code,
   no quantization config, safetensors weights, no missing tensors, finite
   floating-point weights) and that its tokenizer is lossless;
2. counts parameters from the loaded weights and enforces the fixed budget
   (no more parameters than the reference compressed model, 311,449,472);
3. runs the fixed zero-shot protocol on fixed development subsets of the
   training splits: MMLU (acc), HellaSwag, ARC-Challenge, ARC-Easy and
   PIQA (acc_norm), WinoGrande (acc, partial scoring) and 5-shot GSM8K
   (greedy generation, strict match), following LM-Evaluation-Harness prompts;
4. reports retention against frozen dense-model numbers kept in this folder.

Any failure (load error, constraint violation, non-finite outputs) gives that
method the worst value of every scored metric; other methods are unaffected.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import traceback
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DATA_DIR = HERE / "downloads"
DENSE_REFERENCE_PATH = HERE / "dense_reference.json"
FEWSHOT_PATH = HERE / "gsm8k_fewshot.json"
SUBMISSIONS_DIR = REPO_ROOT / "submissions"
DENSE_MODEL_DIR = REPO_ROOT / "data" / "downloads" / "models" / "Qwen2.5-0.5B"
DEFAULT_OUTPUT = REPO_ROOT / "scoring" / "scores_train.json"

EXPERIMENT = "qwen25_05b_35pct"
SLICE = "train"
PROTOCOL = "lm-eval-style zero-shot MC (acc / acc_norm) + 5-shot GSM8K strict match, bf16, fixed subsets of official train splits"

DENSE_PARAMS = 494_032_768          # Qwen2.5-0.5B, counted from its weights
PARAM_BUDGET = 311_449_472          # reference compressed model (V'=49,536, I'=3,456)
MAX_LENGTH = 2048                   # context window used for scoring (left truncation)
GEN_MAX_TOKENS = 256
GEN_UNTIL = ["Question:", "</s>", "<|im_end|>", "<|endoftext|>"]
MAX_NONFINITE_FRACTION = 1e-3
MAX_ROUNDTRIP_FAILURE_FRACTION = 0.01

TASKS = ["mmlu", "hellaswag", "winogrande", "arc_challenge", "arc_easy", "piqa", "gsm8k"]
TASK_METRIC = {
    "mmlu": "mmlu_acc",
    "hellaswag": "hellaswag_acc_norm",
    "winogrande": "winogrande_acc",
    "arc_challenge": "arc_challenge_acc_norm",
    "arc_easy": "arc_easy_acc_norm",
    "piqa": "piqa_acc_norm",
    "gsm8k": "gsm8k_strict_match",
}
NORMALIZED_TASKS = {"hellaswag", "arc_challenge", "arc_easy", "piqa"}
HARD_TASKS = ["mmlu", "gsm8k"]
SUBSET_SIZES = {          # evenly spaced rows of each training split (None = all rows)
    "mmlu": None,           # MMLU validation split, 1,531 questions
    "hellaswag": 2000,
    "winogrande": 2000,
    "arc_challenge": None,  # ARC-Challenge train, 1,119 questions
    "arc_easy": 2000,
    "piqa": 2000,
    "gsm8k": 500,           # GSM8K train rows after the five few-shot exemplars
}
MIN_COUNTS = {"mmlu": 1500, "hellaswag": 2000, "winogrande": 2000, "arc_challenge": 1100, "arc_easy": 2000, "piqa": 2000, "gsm8k": 500}
SCORED_METRICS = ["downstream_avg", "downstream_retention_pct", "hard_task_avg"]


class SubmissionError(Exception):
    """The submission violates the contract; it is scored as a failed run."""


# --------------------------------------------------------------------------- data

def _parquet_rows(path: Path) -> list[dict]:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def _hellaswag_preprocess(text: str) -> str:
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    text = text.replace("  ", " ")
    return text


def _mc_item(task: str, contexts: list[str], continuations: list[str], gold: int, norm_texts: list[str] | None) -> dict:
    return {"task": task, "contexts": contexts, "continuations": continuations, "gold": int(gold), "norm_texts": norm_texts}


def build_mmlu(rows: list[dict]) -> list[dict]:
    items = []
    for row in rows:
        subject = str(row["subject"]).replace("_", " ")
        choices = [str(c) for c in row["choices"]]
        ctx = (
            f"The following are multiple choice questions (with answers) about {subject}.\n\n"
            + str(row["question"]).strip()
            + "".join(f"\n{letter}. {choice}" for letter, choice in zip("ABCD", choices))
            + "\nAnswer:"
        )
        items.append(_mc_item("mmlu", [ctx] * 4, [" A", " B", " C", " D"], int(row["answer"]), None))
    return items


def build_hellaswag(rows: list[dict]) -> list[dict]:
    items = []
    for row in rows:
        ctx = str(row["ctx_a"]) + " " + str(row["ctx_b"]).capitalize()
        query = _hellaswag_preprocess(str(row["activity_label"]) + ": " + ctx)
        choices = [_hellaswag_preprocess(str(e)) for e in row["endings"]]
        items.append(_mc_item("hellaswag", [query] * len(choices), [" " + c for c in choices], int(row["label"]), choices))
    return items


def build_arc(task: str, rows: list[dict]) -> list[dict]:
    items = []
    for row in rows:
        labels = [str(x) for x in row["choices"]["label"]]
        texts = [str(x) for x in row["choices"]["text"]]
        ctx = "Question: " + str(row["question"]) + "\nAnswer:"
        items.append(_mc_item(task, [ctx] * len(texts), [" " + t for t in texts], labels.index(str(row["answerKey"])), texts))
    return items


def build_piqa(goals: list[dict], labels: list[str]) -> list[dict]:
    items = []
    for row, label in zip(goals, labels):
        sols = [str(row["sol1"]), str(row["sol2"])]
        ctx = "Question: " + str(row["goal"]) + "\nAnswer:"
        items.append(_mc_item("piqa", [ctx, ctx], [" " + s for s in sols], int(label), sols))
    return items


def build_winogrande(rows: list[dict]) -> list[dict]:
    items = []
    for row in rows:
        sentence = str(row["sentence"])
        idx = sentence.index("_")
        target = " " + sentence[idx + 1:].strip()
        contexts = [sentence[:idx] + str(row["option1"]), sentence[:idx] + str(row["option2"])]
        items.append(_mc_item("winogrande", contexts, [target, target], int(row["answer"]) - 1, None))
    return items


def gsm8k_prompt(question: str, exemplars: list[dict]) -> str:
    shots = "".join(f"Question: {ex['question']}\nAnswer: {ex['answer']}\n\n" for ex in exemplars)
    return shots + f"Question: {question}\nAnswer:"


def build_gsm8k(rows: list[dict], exemplars: list[dict]) -> list[dict]:
    return [{"task": "gsm8k", "prompt": gsm8k_prompt(str(r["question"]), exemplars), "answer": str(r["answer"])} for r in rows]


def _spaced(rows: list, size: int | None) -> list:
    if size is None or size >= len(rows):
        return list(rows)
    step = (len(rows) - 1) / (size - 1)
    return [rows[round(i * step)] for i in range(size)]


def _valid_arc(rows: list[dict]) -> list[dict]:
    return [r for r in rows if str(r["answerKey"]) in [str(x) for x in r["choices"]["label"]]]


def load_dev_items() -> dict[str, list[dict]]:
    piqa_rows = [json.loads(x) for x in (DATA_DIR / "piqa" / "train.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    piqa_labels = [x.strip() for x in (DATA_DIR / "piqa" / "train-labels.lst").read_text(encoding="utf-8").splitlines() if x.strip()]
    piqa_pairs = _spaced(list(zip(piqa_rows, piqa_labels)), SUBSET_SIZES["piqa"])
    exemplars = json.loads(FEWSHOT_PATH.read_text(encoding="utf-8"))["exemplars"]
    gsm_rows = _parquet_rows(DATA_DIR / "gsm8k" / "train.parquet")[len(exemplars):]
    items = {
        "mmlu": build_mmlu(_spaced(_parquet_rows(DATA_DIR / "mmlu" / "validation.parquet"), SUBSET_SIZES["mmlu"])),
        "hellaswag": build_hellaswag(_spaced(_parquet_rows(DATA_DIR / "hellaswag" / "train.parquet"), SUBSET_SIZES["hellaswag"])),
        "winogrande": build_winogrande(_spaced(_parquet_rows(DATA_DIR / "winogrande" / "train.parquet"), SUBSET_SIZES["winogrande"])),
        "arc_challenge": build_arc("arc_challenge", _spaced(_valid_arc(_parquet_rows(DATA_DIR / "arc_challenge" / "train.parquet")), SUBSET_SIZES["arc_challenge"])),
        "arc_easy": build_arc("arc_easy", _spaced(_valid_arc(_parquet_rows(DATA_DIR / "arc_easy" / "train.parquet")), SUBSET_SIZES["arc_easy"])),
        "piqa": build_piqa([r for r, _ in piqa_pairs], [lab for _, lab in piqa_pairs]),
        "gsm8k": build_gsm8k(_spaced(gsm_rows, SUBSET_SIZES["gsm8k"]), exemplars),
    }
    for task, minimum in MIN_COUNTS.items():
        if len(items[task]) < minimum:
            raise RuntimeError(f"development set for {task} has {len(items[task])} items, expected at least {minimum}; rerun scripts/download.sh")
    return items


# ------------------------------------------------------------------ answer checks

_GSM_STRICT = re.compile(r"#### (\-?[0-9\.\,]+)")
_GSM_IGNORE = [",", "\\$", "(?s).*#### ", "\\.$"]


def _gsm_normalize(text: str) -> str:
    for pattern in _GSM_IGNORE:
        text = re.sub(pattern, "", text)
    return text.lower()


def gsm8k_correct(generation: str, answer: str) -> bool:
    match = _GSM_STRICT.search(generation)
    if not match:
        return False
    return _gsm_normalize(match.group(1)) == _gsm_normalize(answer)


def cut_at_stops(text: str, stops: list[str]) -> str:
    for stop in stops:
        if stop:
            text = text.split(stop)[0]
    return text


def argmax_choice(values: list[float]) -> int:
    best, best_value = 0, -math.inf
    for i, v in enumerate(values):
        v = v if math.isfinite(v) else -math.inf
        if v > best_value:
            best, best_value = i, v
    return best


def split_context(context: str, continuation: str) -> tuple[str, str]:
    """LM-Evaluation-Harness moves trailing context whitespace onto the continuation."""
    n_spaces = len(context) - len(context.rstrip())
    if n_spaces > 0:
        continuation = context[-n_spaces:] + continuation
        context = context[:-n_spaces]
    return context, continuation


# ----------------------------------------------------------------------- scoring

class Scorer:
    def __init__(self, model, tokenizer, device, vocab_rows: int, token_budget: int, gen_batch: int):
        self.model = model
        self.tok = tokenizer
        self.device = device
        self.vocab_rows = vocab_rows
        self.token_budget = token_budget
        self.gen_batch = gen_batch
        self.nonfinite = 0
        self.total = 0

    def encode_many(self, texts: list[str]) -> dict[str, list[int]]:
        unique = sorted(set(texts))
        out: dict[str, list[int]] = {}
        for start in range(0, len(unique), 4096):
            chunk = unique[start:start + 4096]
            ids = self.tok(chunk, add_special_tokens=False)["input_ids"]
            for text, seq in zip(chunk, ids):
                seq = list(seq)
                if text and not seq:
                    raise SubmissionError("tokenizer produced no tokens for non-empty text")
                if seq and (max(seq) >= self.vocab_rows or min(seq) < 0):
                    raise SubmissionError("tokenizer produced ids outside the embedding matrix")
                out[text] = seq
        return out

    def loglikelihoods(self, pairs: list[tuple[str, str]]) -> list[float]:
        import torch

        shifted = [split_context(c, x) for c, x in pairs]
        ctx_ids = self.encode_many([c for c, _ in shifted])
        whole_ids = self.encode_many([c + x for c, x in shifted])
        cont_fallback = self.encode_many([x for _, x in shifted])

        unique_index: dict[tuple, int] = {}
        unique_inputs: list[list[int]] = []
        unique_rows: list[int] = []
        req_unique, req_targets = [], []
        for ctx, cont in shifted:
            c_ids = ctx_ids[ctx]
            cont_ids = whole_ids[ctx + cont][len(c_ids):]
            if not cont_ids:
                cont_ids = cont_fallback[cont]
            full = (c_ids + cont_ids)[-(MAX_LENGTH + 1):]
            inp = full[:-1]
            n = min(len(cont_ids), len(inp))
            key = tuple(inp)
            if key not in unique_index:
                unique_index[key] = len(unique_inputs)
                unique_inputs.append(inp)
                unique_rows.append(0)
            u = unique_index[key]
            unique_rows[u] = max(unique_rows[u], n)
            req_unique.append(u)
            req_targets.append(cont_ids[len(cont_ids) - n:])

        by_unique: dict[int, list[int]] = {}
        for r, u in enumerate(req_unique):
            by_unique.setdefault(u, []).append(r)

        results = [0.0] * len(pairs)
        order = sorted(range(len(unique_inputs)), key=lambda u: (-len(unique_inputs[u]), u))
        batches, current, current_max = [], [], 0
        for u in order:
            length = len(unique_inputs[u])
            new_max = max(current_max, length)
            if current and (new_max * (len(current) + 1) > self.token_budget or len(current) >= 512):
                batches.append(current)
                current, new_max = [], length
            current.append(u)
            current_max = new_max
        if current:
            batches.append(current)

        lm_head = self.model.get_output_embeddings()
        with torch.inference_mode():
            for batch in batches:
                width = max(len(unique_inputs[u]) for u in batch)
                ids = torch.zeros((len(batch), width), dtype=torch.long)
                for b, u in enumerate(batch):
                    seq = unique_inputs[u]
                    ids[b, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                hidden = self.model.model(input_ids=ids.to(self.device), use_cache=False).last_hidden_state
                row_b, row_t, pair_row, pair_tok, pair_req = [], [], [], [], []
                for b, u in enumerate(batch):
                    length = len(unique_inputs[u])
                    n_rows = unique_rows[u]
                    base = len(row_b)
                    for t in range(length - n_rows, length):
                        row_b.append(b)
                        row_t.append(t)
                    for r in by_unique[u]:
                        targets = req_targets[r]
                        offset = n_rows - len(targets)
                        for j, tok in enumerate(targets):
                            pair_row.append(base + offset + j)
                            pair_tok.append(tok)
                            pair_req.append(r)
                states = hidden[torch.tensor(row_b, device=hidden.device), torch.tensor(row_t, device=hidden.device)]
                pair_row_t = torch.tensor(pair_row, dtype=torch.long)
                pair_tok_t = torch.tensor(pair_tok, dtype=torch.long)
                values = torch.empty(len(pair_row), dtype=torch.float64)
                chunk = 1024
                for start in range(0, states.shape[0], chunk):
                    stop = min(start + chunk, states.shape[0])
                    logits = lm_head(states[start:stop]).float()
                    lse = torch.logsumexp(logits, dim=-1)
                    mask = (pair_row_t >= start) & (pair_row_t < stop)
                    if mask.any():
                        rows = (pair_row_t[mask] - start).to(logits.device)
                        toks = pair_tok_t[mask].to(logits.device)
                        values[mask] = (logits[rows, toks] - lse[rows]).double().cpu()
                values = values.tolist()
                for value, r in zip(values, pair_req):
                    results[r] += value
        for v in results:
            self.total += 1
            if not math.isfinite(v):
                self.nonfinite += 1
        return results

    def generate(self, prompts: list[str]) -> list[str]:
        import torch
        from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList

        enc = self.encode_many(prompts)
        tok = self.tok
        stops = GEN_UNTIL

        class _StopOnStrings(StoppingCriteria):
            def __init__(self, prompt_width: int, batch: int):
                self.prompt_width = prompt_width
                self.done = [False] * batch

            def __call__(self, input_ids, scores, **kwargs):
                start = max(self.prompt_width, input_ids.shape[1] - 12)
                tails = input_ids[:, start:].tolist()
                for b, tail_ids in enumerate(tails):
                    if self.done[b]:
                        continue
                    tail = tok.decode(tail_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                    if any(s in tail for s in stops):
                        self.done[b] = True
                return torch.tensor(self.done, dtype=torch.bool, device=input_ids.device)

        self.model.generation_config = GenerationConfig()
        gen_config = GenerationConfig(
            max_new_tokens=GEN_MAX_TOKENS, do_sample=False, num_beams=1, pad_token_id=0,
            eos_token_id=None, bos_token_id=None, use_cache=True,
        )
        order = sorted(range(len(prompts)), key=lambda i: (-len(enc[prompts[i]]), i))
        outputs = [""] * len(prompts)
        with torch.inference_mode():
            for start in range(0, len(order), self.gen_batch):
                batch = order[start:start + self.gen_batch]
                seqs = [enc[prompts[i]][-(MAX_LENGTH - GEN_MAX_TOKENS):] for i in batch]
                width = max(len(s) for s in seqs)
                ids = torch.zeros((len(batch), width), dtype=torch.long)
                mask = torch.zeros((len(batch), width), dtype=torch.long)
                for b, seq in enumerate(seqs):
                    ids[b, width - len(seq):] = torch.tensor(seq, dtype=torch.long)
                    mask[b, width - len(seq):] = 1
                criteria = StoppingCriteriaList([_StopOnStrings(width, len(batch))])
                out = self.model.generate(
                    input_ids=ids.to(self.device), attention_mask=mask.to(self.device),
                    generation_config=gen_config, stopping_criteria=criteria,
                )
                for b, i in enumerate(batch):
                    text = tok.decode(out[b, width:].tolist(), skip_special_tokens=False, clean_up_tokenization_spaces=False)
                    outputs[i] = cut_at_stops(text, stops)
        return outputs


def score_items(scorer: Scorer, items: dict[str, list[dict]]) -> tuple[dict[str, float], dict[str, list[int]]]:
    metrics: dict[str, float] = {}
    details: dict[str, list[int]] = {}
    for task in TASKS:
        task_items = items[task]
        if task == "gsm8k":
            generations = scorer.generate([it["prompt"] for it in task_items])
            correct = [int(gsm8k_correct(g, it["answer"])) for g, it in zip(generations, task_items)]
        else:
            pairs, spans = [], []
            for it in task_items:
                spans.append((len(pairs), len(it["continuations"])))
                pairs.extend(zip(it["contexts"], it["continuations"]))
            lls = scorer.loglikelihoods(pairs)
            correct = []
            for it, (start, k) in zip(task_items, spans):
                values = lls[start:start + k]
                if task in NORMALIZED_TASKS:
                    values = [v / max(len(text), 1) for v, text in zip(values, it["norm_texts"])]
                correct.append(int(argmax_choice(values) == it["gold"]))
        details[task] = correct
        metrics[TASK_METRIC[task]] = 100.0 * sum(correct) / len(correct)
    return metrics, details


def summarize(task_metrics: dict[str, float], dense: dict | None) -> dict[str, float]:
    avg = sum(task_metrics[TASK_METRIC[t]] for t in TASKS) / len(TASKS)
    out = {
        "downstream_avg": avg,
        "downstream_retention_pct": 100.0 * avg / dense["downstream_avg"] if dense else 100.0,
        "hard_task_avg": sum(task_metrics[TASK_METRIC[t]] for t in HARD_TASKS) / len(HARD_TASKS),
    }
    out.update(task_metrics)
    return out


# ------------------------------------------------------------------- loading/gate

def roundtrip_sample(items: dict[str, list[dict]]) -> list[str]:
    texts: list[str] = []
    for task in TASKS:
        for it in items[task][::10]:
            if task == "gsm8k":
                texts.append(it["prompt"])
            else:
                texts.extend(c + x for c, x in zip(it["contexts"], it["continuations"]))
    return texts


def load_submission(path: Path, device, enforce_budget: bool):
    import torch
    from transformers import AutoTokenizer, Qwen2ForCausalLM

    cfg_path = path / "config.json"
    if not cfg_path.is_file():
        raise SubmissionError("missing config.json")
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise SubmissionError(f"unreadable config.json: {exc}") from exc
    if cfg.get("model_type") != "qwen2":
        raise SubmissionError(f"model_type must be qwen2, got {cfg.get('model_type')!r}")
    if cfg.get("architectures") not in (None, ["Qwen2ForCausalLM"]):
        raise SubmissionError(f"architectures must be ['Qwen2ForCausalLM'], got {cfg.get('architectures')!r}")
    for key in ("auto_map", "quantization_config"):
        if key in cfg:
            raise SubmissionError(f"config.json may not contain {key!r}")
    if not any(path.glob("*.safetensors")):
        raise SubmissionError("no *.safetensors weights")

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    try:
        model, info = Qwen2ForCausalLM.from_pretrained(
            path, torch_dtype=dtype, use_safetensors=True, attn_implementation="sdpa",
            output_loading_info=True, local_files_only=True, low_cpu_mem_usage=True,
        )
    except Exception as exc:  # noqa: BLE001
        raise SubmissionError(f"model failed to load as Qwen2ForCausalLM: {type(exc).__name__}: {exc}") from exc
    tied = bool(model.config.tie_word_embeddings)
    missing = [k for k in info.get("missing_keys", []) if not (tied and k == "lm_head.weight")]
    if missing or info.get("mismatched_keys") or info.get("error_msgs"):
        raise SubmissionError(f"checkpoint does not match its config: missing={missing[:5]} mismatched={info.get('mismatched_keys', [])[:5]}")
    model.to(device)
    model.eval()

    n_params = 0
    for p in model.parameters():
        if not p.is_floating_point():
            raise SubmissionError("non floating-point parameter")
        if not bool(torch.isfinite(p).all()):
            raise SubmissionError("non-finite weights")
        n_params += p.numel()
    if n_params <= 0:
        raise SubmissionError("model has no parameters")
    embed = model.get_input_embeddings().weight
    head = model.get_output_embeddings()
    if head is None or head.weight.shape[0] != embed.shape[0]:
        raise SubmissionError("output head does not match the embedding vocabulary")
    structure = {
        "param_count": n_params,
        "vocab_size": int(embed.shape[0]),
        "intermediate_size": int(model.config.intermediate_size),
        "num_hidden_layers": int(model.config.num_hidden_layers),
        "hidden_size": int(model.config.hidden_size),
    }
    if enforce_budget and n_params > PARAM_BUDGET:
        raise SubmissionError(f"{n_params} parameters exceeds the budget of {PARAM_BUDGET}", structure)

    try:
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=False, local_files_only=True)
    except Exception as exc:  # noqa: BLE001
        raise SubmissionError(f"tokenizer failed to load: {type(exc).__name__}: {exc}", structure) from exc
    return model, tokenizer, structure


def check_roundtrip(tokenizer, texts: list[str]) -> float:
    failures = 0
    for text in texts:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        decoded = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if decoded != unicodedata.normalize("NFC", text):
            failures += 1
    return failures / max(len(texts), 1)


def worst_result(structure: dict | None) -> dict[str, float]:
    out = {m: 0.0 for m in SCORED_METRICS}
    out.update({TASK_METRIC[t]: 0.0 for t in TASKS})
    out.update(structure_metrics(structure))
    return out


def structure_metrics(structure: dict | None) -> dict[str, float]:
    if not structure:
        structure = {"param_count": DENSE_PARAMS, "vocab_size": 151936, "intermediate_size": 4864}
    return {
        "param_count_m": structure["param_count"] / 1e6,
        "pruning_ratio_pct": 100.0 * (1.0 - structure["param_count"] / DENSE_PARAMS),
        "vocab_size": float(structure["vocab_size"]),
        "intermediate_size": float(structure["intermediate_size"]),
    }


def evaluate_model(path: Path, items: dict, device, dense: dict | None, enforce_budget: bool, args) -> tuple[dict, dict, dict]:
    started = time.time()
    model, tokenizer, structure = load_submission(path, device, enforce_budget)
    rt_fail = check_roundtrip(tokenizer, roundtrip_sample(items))
    if rt_fail > MAX_ROUNDTRIP_FAILURE_FRACTION:
        raise SubmissionError(f"tokenizer is not lossless on {100 * rt_fail:.2f}% of sampled development texts", structure)
    scorer = Scorer(model, tokenizer, device, structure["vocab_size"], args.token_budget, args.gen_batch)
    task_metrics, details = score_items(scorer, items)
    if scorer.nonfinite > MAX_NONFINITE_FRACTION * max(scorer.total, 1):
        raise SubmissionError(f"{scorer.nonfinite} of {scorer.total} log-likelihoods are not finite", structure)
    result = summarize(task_metrics, dense)
    result.update(structure_metrics(structure))
    diag = {
        "status": "ok",
        "seconds": round(time.time() - started, 1),
        "tokenizer_roundtrip_failure_fraction": rt_fail,
        "nonfinite_loglikelihoods": scorer.nonfinite,
        **{k: v for k, v in structure.items()},
    }
    del model
    return result, diag, details


# ------------------------------------------------------------------------- output

def discover_submissions(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith((".", "_")))


def write_scores(output: Path, results: dict, diagnostics: dict, dense: dict | None) -> None:
    payload = {
        "experiments": {
            EXPERIMENT: {
                "slice": SLICE,
                "protocol": PROTOCOL,
                "param_budget": PARAM_BUDGET,
                "dense_param_count": DENSE_PARAMS,
                "dense_reference": dense,
                "diagnostics": diagnostics,
                "results": results,
            }
        }
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(output)


def pick_device():
    import torch

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        return torch.device("cuda")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--submissions-dir", type=Path, default=SUBMISSIONS_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--details-dir", type=Path, default=Path(os.environ["EVAL_DETAILS_DIR"]) if os.environ.get("EVAL_DETAILS_DIR") else None,
                        help="optional per-example correctness dump (default: $EVAL_DETAILS_DIR)")
    parser.add_argument("--write-dense-reference", action="store_true", help="maintainers: evaluate the dense model and freeze its numbers")
    parser.add_argument("--dense-reference", type=Path, default=DENSE_REFERENCE_PATH, help="frozen dense numbers (read, or written with --write-dense-reference)")
    parser.add_argument("--limit-per-task", type=int, default=None, help="debugging only: score the first N items per task")
    parser.add_argument("--token-budget", type=int, default=24576)
    parser.add_argument("--gen-batch", type=int, default=96)
    args = parser.parse_args()

    device = pick_device()
    items = load_dev_items()
    if args.limit_per_task:
        items = {task: rows[: args.limit_per_task] for task, rows in items.items()}

    if args.write_dense_reference:
        result, diag, details = evaluate_model(DENSE_MODEL_DIR, items, device, None, False, args)
        import torch
        import transformers

        dense = {k: result[k] for k in ["downstream_avg", "hard_task_avg"] + [TASK_METRIC[t] for t in TASKS]}
        dense.update({
            "model": "Qwen/Qwen2.5-0.5B",
            "param_count": diag["param_count"],
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "seconds": diag["seconds"],
        })
        args.dense_reference.parent.mkdir(parents=True, exist_ok=True)
        args.dense_reference.write_text(json.dumps(dense, indent=2) + "\n", encoding="utf-8")
        if args.details_dir:
            args.details_dir.mkdir(parents=True, exist_ok=True)
            (args.details_dir / "dense_qwen25_05b.json").write_text(json.dumps(details), encoding="utf-8")
        print(json.dumps(dense, indent=2))
        return

    dense = json.loads(args.dense_reference.read_text(encoding="utf-8"))
    submissions = discover_submissions(args.submissions_dir)
    if args.limit_per_task:
        print(f"[eval/{SLICE}] WARNING: --limit-per-task {args.limit_per_task} is a debugging mode, not the benchmark", file=sys.stderr)
    results = {p.name: worst_result(None) for p in submissions}
    diagnostics = {p.name: {"status": "pending"} for p in submissions}
    write_scores(args.output, results, diagnostics, dense)
    for path in submissions:
        name = path.name
        print(f"[eval/train] scoring {name}", flush=True)
        try:
            result, diag, details = evaluate_model(path, items, device, dense, True, args)
            if args.details_dir:
                args.details_dir.mkdir(parents=True, exist_ok=True)
                (args.details_dir / f"{name}.json").write_text(json.dumps(details), encoding="utf-8")
        except SubmissionError as exc:
            structure = exc.args[1] if len(exc.args) > 1 else None
            result, diag = worst_result(structure), {"status": "failed", "reason": str(exc.args[0])}
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            result, diag = worst_result(None), {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
        finally:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
        results[name] = result
        diagnostics[name] = diag
        write_scores(args.output, results, diagnostics, dense)
        print(json.dumps({name: {k: round(v, 4) for k, v in result.items()}, "diag": diag}), flush=True)
    if not submissions:
        print(f"[eval/train] no submissions under {args.submissions_dir}", file=sys.stderr)


if __name__ == "__main__":
    main()
