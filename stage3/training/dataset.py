"""Stage-3 data: the frozen 1,800-row subsets of two source tasks -> tokenized, assistant-masked features, paired per epoch
(stage3 plan rev 2, decision D8).  A training item is a PAIR (one dialogue of source A, one of source B); every dialogue of
both sources is used exactly once per epoch and the pairing is re-drawn every epoch from the seed (PairedDataset.set_epoch,
called by PairingCallback).  Validation items are plain single dialogues (one dataset per source).  No packing, no truncation."""

from __future__ import annotations

import hashlib
import json
from typing import Dict, List

import numpy as np
import torch
from tqdm.auto import tqdm

from assistant_masking import IGNORE_INDEX, build_input_and_labels

SCHEMAS = {"circuit": "circuit_sft_v1", "movie": "movie_sft_v2", "word": "word_sft_v2"}
SCHEMAS_C = {t: s + "_c" for t, s in SCHEMAS.items()}     # Track C: the same dialogues in the canonical envelope (stage3/canonical/)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_sft_rows(path: str, task: str, canonical: bool = False) -> List[dict]:
    """Rows of a frozen SFT file / subset (or its Track C canonical copy): schema of the task, alternating roles ending with an assistant message."""
    rows = []
    want = (SCHEMAS_C if canonical else SCHEMAS)[task]
    with open(path) as f:
        for ln, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("schema_version") != want:
                raise ValueError(f"{path}:{ln}: schema {r.get('schema_version')} != {want}")
            msgs = r["messages"]
            if msgs[-1]["role"] != "assistant" or msgs[0]["role"] not in ("system", "user"):
                raise ValueError(f"{path}:{ln}: dialogue must end with an assistant message")
            for a, b in zip(msgs, msgs[1:]):          # consecutive user messages are legal (environment answer + last-turn prompt)
                if a["role"] == b["role"] == "assistant":
                    raise ValueError(f"{path}:{ln}: two consecutive assistant messages")
            rows.append(r)
    return rows


def tokenize_rows(tokenizer, rows: List[dict], task: str, desc: str = "tokenize", supervise_eot: bool = True,
                  show_progress: bool = True) -> List[Dict[str, list]]:
    feats = []
    for r in tqdm(rows, desc=desc, disable=not show_progress, dynamic_ncols=True):
        f = build_input_and_labels(tokenizer, r["messages"], supervise_eot=supervise_eot)
        feats.append({"input_ids": f["input_ids"], "labels": f["labels"], "attention_mask": f["attention_mask"],
                      "episode_id": r["episode_id"], "task": task})
    return feats


def length_stats(feats: List[Dict[str, list]]) -> dict:
    L = np.array([len(f["input_ids"]) for f in feats])
    S = np.array([sum(1 for l in f["labels"] if l != IGNORE_INDEX) for f in feats])
    return {"n": int(len(L)), "min": int(L.min()), "mean": float(L.mean()), "p50": float(np.percentile(L, 50)),
            "p90": float(np.percentile(L, 90)), "p95": float(np.percentile(L, 95)), "p99": float(np.percentile(L, 99)),
            "max": int(L.max()), "supervised_tokens_total": int(S.sum()), "supervised_tokens_mean": float(S.mean()),
            "supervised_tokens_min": int(S.min()), "supervised_tokens_max": int(S.max())}


def assert_no_truncation(stats: dict, max_seq_length: int, name: str):
    if stats["max"] > max_seq_length:
        raise RuntimeError(f"{name}: longest sequence {stats['max']} > max_seq_length {max_seq_length}; raise max_seq_length instead of truncating")


def _item(f: Dict[str, list]) -> Dict[str, list]:
    return {"input_ids": f["input_ids"], "labels": f["labels"], "attention_mask": f["attention_mask"]}


class PlainDataset(torch.utils.data.Dataset):
    """Single dialogues (validation)."""

    def __init__(self, feats: List[Dict[str, list]]):
        self.feats = feats

    def __len__(self):
        return len(self.feats)

    def __getitem__(self, i):
        return _item(self.feats[i])


class PairedDataset(torch.utils.data.Dataset):
    """Item i of epoch e = (A[perm_A(e)[i]], B[perm_B(e)[i]]) with independent seeded permutations per epoch; len = n."""

    def __init__(self, feats_a: List[Dict[str, list]], feats_b: List[Dict[str, list]], seed: int):
        assert len(feats_a) == len(feats_b) and len(feats_a) > 0, (len(feats_a), len(feats_b))
        self.a, self.b, self.seed = feats_a, feats_b, int(seed)
        self.epoch = 0
        self._perms = None
        self.set_epoch(0)

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)
        ra = np.random.RandomState(self.seed * 7919 + 2 * self.epoch)
        rb = np.random.RandomState(self.seed * 7919 + 2 * self.epoch + 1)
        self._perms = (ra.permutation(len(self.a)), rb.permutation(len(self.b)))

    def __len__(self):
        return len(self.a)

    def __getitem__(self, i):
        pa, pb = self._perms
        return {"a": _item(self.a[int(pa[i])]), "b": _item(self.b[int(pb[i])])}


class PadCollator:
    """Right-pad to the longest sequence; padded labels = -100.  Paired items -> {'a': batch, 'b': batch}; plain -> batch."""

    def __init__(self, pad_token_id: int):
        self.pad = pad_token_id

    def _pad(self, batch):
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

    def __call__(self, batch):
        if batch and "a" in batch[0]:
            return {"a": self._pad([x["a"] for x in batch]), "b": self._pad([x["b"] for x in batch])}
        return self._pad(batch)
