"""Frozen circuit_sft_v1 JSONL -> tokenized, assistant-masked features (no packing,
no truncation, natural row order).  Tokenization is done in the training
pipeline; the JSONL files are never modified."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from typing import Dict, List, Optional

import numpy as np
import torch
from tqdm.auto import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from assistant_masking import IGNORE_INDEX, build_input_and_labels  # noqa: E402

SFT_SCHEMA = "circuit_sft_v1"
EXPECTED_MESSAGES = 40      # system + config + 18*(query, answer) + last-turn + guess


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_sft_rows(path: str) -> List[dict]:
    rows = []
    with open(path) as f:
        for ln, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("schema_version") != SFT_SCHEMA:
                raise ValueError(f"{path}:{ln}: schema {r.get('schema_version')} != {SFT_SCHEMA}")
            if len(r["messages"]) != EXPECTED_MESSAGES:
                raise ValueError(f"{path}:{ln}: {len(r['messages'])} messages != {EXPECTED_MESSAGES}")
            rows.append(r)
    return rows


def tokenize_rows(tokenizer, rows: List[dict], desc: str = "tokenize", supervise_eot: bool = True,
                  show_progress: bool = True) -> List[Dict[str, list]]:
    feats = []
    for r in tqdm(rows, desc=desc, disable=not show_progress, dynamic_ncols=True):
        f = build_input_and_labels(tokenizer, r["messages"], supervise_eot=supervise_eot)
        feats.append({"input_ids": f["input_ids"], "labels": f["labels"],
                      "attention_mask": f["attention_mask"], "episode_id": r["episode_id"]})
    return feats


def length_stats(feats: List[Dict[str, list]]) -> dict:
    L = np.array([len(f["input_ids"]) for f in feats])
    S = np.array([sum(1 for l in f["labels"] if l != IGNORE_INDEX) for f in feats])
    return {"n": int(len(L)), "min": int(L.min()), "mean": float(L.mean()), "p50": float(np.percentile(L, 50)),
            "p90": float(np.percentile(L, 90)), "p95": float(np.percentile(L, 95)),
            "p99": float(np.percentile(L, 99)), "max": int(L.max()),
            "supervised_tokens_total": int(S.sum()), "supervised_tokens_mean": float(S.mean())}


class SFTDataset(torch.utils.data.Dataset):
    def __init__(self, feats: List[Dict[str, list]]):
        self.feats = feats

    def __len__(self):
        return len(self.feats)

    def __getitem__(self, i):
        f = self.feats[i]
        return {"input_ids": f["input_ids"], "labels": f["labels"], "attention_mask": f["attention_mask"]}


class PadCollator:
    """Right-pad to the longest sequence in the batch; padded labels = -100."""

    def __init__(self, pad_token_id: int):
        self.pad = pad_token_id

    def __call__(self, batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), self.pad, dtype=torch.long)
        lab = torch.full((len(batch), n), IGNORE_INDEX, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k] = torch.tensor(b["input_ids"])
            lab[i, :k] = torch.tensor(b["labels"])
            att[i, :k] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}


def assert_no_truncation(stats: dict, max_seq_length: int, name: str):
    if stats["max"] > max_seq_length:
        raise RuntimeError(f"{name}: longest sequence {stats['max']} > max_seq_length {max_seq_length}; "
                           f"raise max_seq_length instead of truncating")
