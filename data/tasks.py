from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pyarrow.parquet as pq


DATA_ROOT = Path(__file__).resolve().parents[1] / "data"
DOWNLOADS = DATA_ROOT / "downloads"


@dataclass
class MultipleChoiceExample:
    task: str
    example_id: str
    prompt: str
    choices: list[str]
    answer_index: int


def _read_parquet(path: Path) -> list[dict]:
    table = pq.read_table(path)
    return table.to_pylist()


def _limit(rows: Iterable[dict], max_examples: int | None) -> Iterable[dict]:
    for i, row in enumerate(rows):
        if max_examples is not None and i >= max_examples:
            break
        yield row


def load_hellaswag(max_examples: int | None = None) -> list[MultipleChoiceExample]:
    path = DOWNLOADS / "benchmarks" / "hellaswag" / "validation.parquet"
    out = []
    for i, row in enumerate(_limit(_read_parquet(path), max_examples)):
        ctx = row.get("ctx") or (row.get("ctx_a", "") + " " + row.get("ctx_b", "")).strip()
        endings = [str(x) for x in row["endings"]]
        out.append(MultipleChoiceExample("hellaswag", str(row.get("ind", i)), ctx, endings, int(row["label"])))
    return out


def load_arc_easy(max_examples: int | None = None) -> list[MultipleChoiceExample]:
    path = DOWNLOADS / "benchmarks" / "arc_easy" / "validation.parquet"
    out = []
    for i, row in enumerate(_limit(_read_parquet(path), max_examples)):
        labels = list(row["choices"]["label"])
        texts = [str(x) for x in row["choices"]["text"]]
        answer = str(row["answerKey"])
        if answer not in labels:
            continue
        prompt = "Question: " + str(row["question"]) + "\nAnswer:"
        out.append(MultipleChoiceExample("arc_easy", str(row.get("id", i)), prompt, texts, labels.index(answer)))
    return out


def load_arc_challenge(max_examples: int | None = None) -> list[MultipleChoiceExample]:
    path = DOWNLOADS / "benchmarks" / "arc_challenge" / "validation.parquet"
    out = []
    for i, row in enumerate(_limit(_read_parquet(path), max_examples)):
        labels = list(row["choices"]["label"])
        texts = [str(x) for x in row["choices"]["text"]]
        answer = str(row["answerKey"])
        if answer not in labels:
            continue
        prompt = "Question: " + str(row["question"]) + "\nAnswer:"
        out.append(MultipleChoiceExample("arc_challenge", str(row.get("id", i)), prompt, texts, labels.index(answer)))
    return out


def load_winogrande(max_examples: int | None = None) -> list[MultipleChoiceExample]:
    path = DOWNLOADS / "benchmarks" / "winogrande" / "validation.parquet"
    out = []
    for i, row in enumerate(_limit(_read_parquet(path), max_examples)):
        sentence = str(row["sentence"])
        before, after = sentence.split("_", 1)
        choices = [before + str(row["option1"]) + after, before + str(row["option2"]) + after]
        out.append(MultipleChoiceExample("winogrande", str(row.get("qID", i)), "", choices, int(row["answer"]) - 1))
    return out


def load_piqa(max_examples: int | None = None) -> list[MultipleChoiceExample]:
    zip_path = DOWNLOADS / "benchmarks" / "piqa" / "physicaliqa-train-dev.zip"
    out = []
    with zipfile.ZipFile(zip_path) as zf:
        rows = zf.read("physicaliqa-train-dev/dev.jsonl").decode("utf-8").splitlines()
        labels = zf.read("physicaliqa-train-dev/dev-labels.lst").decode("utf-8").splitlines()
    for i, (line, label) in enumerate(_limit(zip(rows, labels), max_examples)):
        row = json.loads(line)
        prompt = "Question: " + str(row["goal"]) + "\nAnswer:"
        choices = [str(row["sol1"]), str(row["sol2"])]
        out.append(MultipleChoiceExample("piqa", str(i), prompt, choices, int(label)))
    return out


def load_mmlu(max_examples: int | None = None) -> list[MultipleChoiceExample]:
    path = DOWNLOADS / "benchmarks" / "mmlu_all" / "test.parquet"
    out = []
    labels = ["A", "B", "C", "D"]
    for i, row in enumerate(_limit(_read_parquet(path), max_examples)):
        choices = [str(x) for x in row["choices"]]
        prompt = "Question: " + str(row["question"]) + "\nAnswer:"
        answer = row["answer"]
        answer_idx = int(answer) if isinstance(answer, int) else labels.index(str(answer))
        out.append(MultipleChoiceExample("mmlu", str(i), prompt, choices, answer_idx))
    return out


TASK_LOADERS = {
    "hellaswag": load_hellaswag,
    "arc_challenge": load_arc_challenge,
    "arc_easy": load_arc_easy,
    "piqa": load_piqa,
    "winogrande": load_winogrande,
    "mmlu": load_mmlu,
}


def load_tasks(tasks: list[str], max_examples: int | None = None) -> list[MultipleChoiceExample]:
    examples: list[MultipleChoiceExample] = []
    for task in tasks:
        examples.extend(TASK_LOADERS[task](max_examples=max_examples))
    return examples


def load_calibration_texts(max_samples: int = 64) -> list[str]:
    c4_path = DOWNLOADS / "calibration" / "c4-train.00000-of-01024.jsonl"
    texts: list[str] = []
    with c4_path.open("r", encoding="utf-8") as f:
        for line in f:
            if len(texts) >= max_samples:
                break
            row = json.loads(line)
            text = str(row.get("text", "")).strip()
            if text:
                texts.append(text)
    return texts
