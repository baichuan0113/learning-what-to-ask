"""Frozen movie_sft_v1 JSONL -> tokenized, assistant-masked features (no packing,
no truncation, natural row order).  Tokenization is done in the training
pipeline; the JSONL files are never modified.

Ported from stage2/circuit/hpc_bundle/training/dataset.py; the schema name and the
expected message count come from the bundle's sft_format.py (24 = system + config +
10 x (question, answer) + last-turn prompt + recommendation) instead of the circuit
constants (circuit_sft_v1 / 40)."""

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
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)
from assistant_masking import IGNORE_INDEX, build_input_and_labels  # noqa: E402
from sft_format import SFT_SCHEMA_VERSION, expected_message_count  # noqa: E402

SFT_SCHEMA = SFT_SCHEMA_VERSION            # "movie_sft_v1"
SFT_SCHEMAS = (SFT_SCHEMA, "movie_sft_v2")     # v2 = belief-scratchpad protocol (same 24-message structure)
EXPECTED_MESSAGES = expected_message_count()   # 24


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


# ---------------------------------------------------------------------------
# movie-specific helper: recover the episode's title lists from the configuration message
# (the SFT record carries no public fields; sft_format.config_message is the only source)
# ---------------------------------------------------------------------------
SEEN_HEADER = "Seen movies (you may ask about these):"
UNSEEN_HEADER = "Unseen movies (recommend one of these at the end):"


def titles_from_config_message(text: str) -> Dict[str, List[str]]:
    """{'seen': [20 titles], 'unseen': [40 titles]} parsed from sft_format.config_message output
    (lines '<k>. <title>: <s1>, ..., <s8>'; titles never contain ': ')."""
    out: Dict[str, List[str]] = {"seen": [], "unseen": []}
    cur: Optional[str] = None
    for line in text.splitlines():
        if line == SEEN_HEADER:
            cur = "seen"
            continue
        if line == UNSEEN_HEADER:
            cur = "unseen"
            continue
        if cur is None:
            continue
        if not line.strip():
            cur = None
            continue
        k, rest = line.split(". ", 1)
        assert k.isdigit() and int(k) == len(out[cur]) + 1, line
        out[cur].append(rest.rsplit(": ", 1)[0])
    return out
