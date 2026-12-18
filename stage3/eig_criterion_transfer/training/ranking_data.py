"""Stage 3b ranking data for training / evaluation: prompt -> Llama-3.1 chat rendering (one user message, generation prompt), the
candidate letter is the FIRST assistant token; teacher soft / hard targets; task-balanced pairs (plan sections 7, 12-14)."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
STAGE3B = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(STAGE3B, "build"))
from s3b_common import K, LETTERS, rng_for  # noqa: E402

PAD_TOKEN = "<|finetune_right_pad_id|>"


def candidate_token_ids(tok) -> List[int]:
    """The letter token ids A-H as the first assistant token; each must be exactly one token and leave the prompt tokens unchanged."""
    base = tok.apply_chat_template([{"role": "user", "content": "Candidate actions:\nA. x\n\nAnswer with exactly one candidate letter.\nAnswer:"}],
                                   tokenize=False, add_generation_prompt=True)
    ids0 = tok(base, add_special_tokens=False)["input_ids"]
    out = []
    for L in LETTERS:
        ids = tok(base + L, add_special_tokens=False)["input_ids"]
        if ids[: len(ids0)] != ids0 or len(ids) != len(ids0) + 1:
            raise RuntimeError(f"candidate letter {L!r} is not a single prefix-stable token after the assistant header")
        out.append(int(ids[-1]))
    assert len(set(out)) == K
    return out


def load_examples(path: str, drop_low_contrast: bool = True) -> List[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if drop_low_contrast and r.get("low_contrast"):
                    continue
                rows.append(r)
    return rows


def render_chat(tok, prompt: str) -> str:
    return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)


def targets_for(ex: dict, condition: str, seed: int) -> Dict[str, object]:
    """teacher (8 probs) + hard index for the training condition: soft = teacher_soft; hard = hard_target; shuffled = teacher_soft
    permuted within the example by a frozen RNG (entropy preserved, plan 3.2); teacher = the ELBO+EIG teacher's own action (bridge)."""
    soft = list(ex["teacher_soft"])
    hard = LETTERS.index(ex["hard_target"])
    if condition == "shuffled":
        perm = rng_for(seed, "shuffle", ex["example_id"]).permutation(K)
        soft = [soft[int(i)] for i in perm]
        hard = int(np.argmax(soft))
    elif condition == "teacher":
        if ex.get("teacher_action_id") is None:
            raise ValueError(f"{ex['example_id']}: condition 'teacher' needs the teacher action in the candidate set (teacher_in_set variant)")
        hard = LETTERS.index(ex["teacher_action_id"])
        soft = [0.0] * K
        soft[hard] = 1.0
    return {"teacher": soft, "hard": hard}


def tokenize_examples(tok, rows: Sequence[dict], condition: str, seed: int, task: str) -> List[dict]:
    feats = []
    for ex in rows:
        ids = tok(render_chat(tok, ex["prompt"]), add_special_tokens=False)["input_ids"]
        t = targets_for(ex, condition, seed)
        feats.append({"input_ids": ids, "teacher": t["teacher"], "hard": t["hard"], "optimal": [LETTERS.index(L) for L in ex["optimal_ids"]],
                      "example_id": ex["example_id"], "task": task, "episode": ex["source_episode_id"]})
    return feats


def length_stats(feats: Sequence[dict]) -> dict:
    L = np.array([len(f["input_ids"]) for f in feats])
    return {"n": int(len(L)), "min": int(L.min()), "mean": float(L.mean()), "p95": float(np.percentile(L, 95)), "max": int(L.max())}


class PlainRankingDataset(torch.utils.data.Dataset):
    def __init__(self, feats):
        self.feats = list(feats)

    def __len__(self):
        return len(self.feats)

    def __getitem__(self, i):
        f = self.feats[i]
        return {"input_ids": f["input_ids"], "teacher": f["teacher"], "hard": f["hard"]}


class PairedRankingDataset(torch.utils.data.Dataset):
    """Item i of epoch e = (A[perm_A(e)[i]], B[perm_B(e)[i]]) with independent seeded permutations; len = min(n_A, n_B) x ... we use
    the larger source's length and cycle the smaller one (every example of the larger source once per epoch)."""

    def __init__(self, feats_a, feats_b, seed: int):
        self.a, self.b, self.seed = list(feats_a), list(feats_b), int(seed)
        self.n = max(len(self.a), len(self.b))
        self.set_epoch(0)

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)
        ra = np.random.RandomState(self.seed * 7919 + 2 * self.epoch)
        rb = np.random.RandomState(self.seed * 7919 + 2 * self.epoch + 1)
        pa = np.concatenate([ra.permutation(len(self.a)) for _ in range((self.n + len(self.a) - 1) // len(self.a))])[: self.n]
        pb = np.concatenate([rb.permutation(len(self.b)) for _ in range((self.n + len(self.b) - 1) // len(self.b))])[: self.n]
        self._perms = (pa, pb)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        pa, pb = self._perms
        fa, fb = self.a[int(pa[i])], self.b[int(pb[i])]
        return {"a": {"input_ids": fa["input_ids"], "teacher": fa["teacher"], "hard": fa["hard"]},
                "b": {"input_ids": fb["input_ids"], "teacher": fb["teacher"], "hard": fb["hard"]}}


class RankingCollator:
    """Right-pad; last_index = position of the last prompt token (whose next-token logits score the candidate letters)."""

    def __init__(self, pad_id: int):
        self.pad = int(pad_id)

    def _pad(self, batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), self.pad, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        last = torch.zeros(len(batch), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k] = torch.tensor(b["input_ids"])
            att[i, :k] = 1
            last[i] = k - 1
        return {"input_ids": ids, "attention_mask": att, "last_index": last,
                "teacher": torch.tensor([b["teacher"] for b in batch], dtype=torch.float32),
                "hard": torch.tensor([b["hard"] for b in batch], dtype=torch.long)}

    def __call__(self, batch):
        if batch and "a" in batch[0]:
            return {"a": self._pad([x["a"] for x in batch]), "b": self._pad([x["b"] for x in batch])}
        return self._pad(batch)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
