"""Frozen word_sft_v1 JSONL -> tokenized, assistant-masked features (no packing, no truncation, natural row order).
Ported from stage2/movie/hpc_bundle_movie/training/dataset.py; the schema name comes from stage2_word_guess.sft_format
and a dialogue has a VARIABLE even number of messages (user instruction + (assistant, feedback)* + final assistant)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from typing import Dict, List

import numpy as np
import torch
from tqdm.auto import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)
from assistant_masking import IGNORE_INDEX, build_input_and_labels  # noqa: E402
from stage2_word_guess.sft_format import SFT_SCHEMA_VERSION  # noqa: E402
from stage2_word_guess.sft_format_v2 import SFT_SCHEMA_VERSION_V2  # noqa: E402

SFT_SCHEMA = SFT_SCHEMA_VERSION            # "word_sft_v1"
SFT_SCHEMAS = (SFT_SCHEMA, SFT_SCHEMA_VERSION_V2)   # v1 candidates scratchpad / action-only; v2 letter-level scratchpad
_VOCAB_RE = re.compile(r"vocabulary: \[([A-Z, ]+)\]")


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
            if r.get("schema_version") not in SFT_SCHEMAS:
                raise ValueError(f"{path}:{ln}: schema {r.get('schema_version')} not in {SFT_SCHEMAS}")
            n = len(r["messages"])
            if n < 2 or n % 2 or n != r.get("n_messages", n) or n != 2 * int(r["n_attempts"]):
                raise ValueError(f"{path}:{ln}: {n} messages inconsistent with n_attempts {r.get('n_attempts')}")
            if r["messages"][0]["role"] != "user" or r["messages"][-1]["role"] != "assistant":
                raise ValueError(f"{path}:{ln}: dialogue must start with the user instruction and end with an assistant attempt")
            rows.append(r)
    return rows


def vocab_from_instruction(text: str) -> List[str]:
    """Recover the ordered 40-word vocabulary from the rendered instruction message."""
    m = _VOCAB_RE.search(text)
    if not m:
        raise ValueError("no vocabulary list in the instruction message")
    return [w.strip() for w in m.group(1).split(",")]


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
