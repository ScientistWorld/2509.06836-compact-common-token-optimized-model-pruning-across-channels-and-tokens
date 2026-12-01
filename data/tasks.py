"""Method-visible data for the Qwen2.5-0.5B compression gym.

Everything here is fetched by ``scripts/download.sh`` into ``data/downloads``:

* ``DENSE_MODEL_DIR`` - the dense Qwen/Qwen2.5-0.5B checkpoint (starting point).
* public C4 text (``en.noblocklist`` shard 0) for calibration or recovery data.

No benchmark data (of any split) is part of ``data/``: development scores come
from ``scripts/evaluate_train.sh``, and benchmark-derived text may not be used to
calibrate or train a model (see ``scoring/CONSTRAINTS.md``).
"""
from __future__ import annotations

import gzip
import json
import random
from pathlib import Path
from typing import Iterator

DATA_ROOT = Path(__file__).resolve().parent
DOWNLOADS = DATA_ROOT / "downloads"
DENSE_MODEL_DIR = DOWNLOADS / "models" / "Qwen2.5-0.5B"
C4_GZ = DOWNLOADS / "calibration" / "c4-train.00000-of-01024.json.gz"
C4_HEAD_JSONL = DOWNLOADS / "calibration" / "c4-train.00000-of-01024.jsonl"


def iter_c4_documents(offset: int = 0) -> Iterator[str]:
    """Non-empty C4 documents of the shard, in file order, starting at ``offset``."""
    with gzip.open(C4_GZ, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < offset:
                continue
            text = str(json.loads(line).get("text", "")).strip()
            if text:
                yield text


def load_calibration_texts(max_samples: int = 256, seed: int | None = None, pool: int = 20000) -> list[str]:
    """Calibration documents.

    ``seed=None``: the first ``max_samples`` documents of the shard (the reference
    setting).  An integer seed samples ``max_samples`` documents from the first
    ``pool`` documents instead.
    """
    if seed is None:
        texts: list[str] = []
        source = C4_HEAD_JSONL if C4_HEAD_JSONL.exists() else None
        if source is not None:
            with source.open("r", encoding="utf-8") as f:
                for line in f:
                    text = str(json.loads(line).get("text", "")).strip()
                    if text:
                        texts.append(text)
                    if len(texts) >= max_samples:
                        return texts
        texts = []
        for text in iter_c4_documents():
            texts.append(text)
            if len(texts) >= max_samples:
                break
        return texts
    docs = []
    for text in iter_c4_documents():
        docs.append(text)
        if len(docs) >= pool:
            break
    return random.Random(seed).sample(docs, max_samples)
