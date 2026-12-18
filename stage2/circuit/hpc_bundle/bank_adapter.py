"""Feed synthetic episode-bank episodes to the Stage-1 models.

The Stage-1 harness (circuit_validation.run_episode) consumes an episode dict
built from an official dataset row.  This adapter builds the same dict from a
bank episode (one JSONL line of train/val/synthetic_test.jsonl), so the three
models -- ELBO + EIG, ELBO + Random, exact Bayes + EIG -- run unchanged on the
synthetic tasks.  Only the hidden theta_star and the public inventory are
used; the symbolic circuits are never touched.

    .venv/bin/python bank_adapter.py --bank data/circuit_decoding/episode_bank_main --split train --n 3

runs every model on the first n episodes of a split and prints the solve turn
per episode (a smoke test for the rollout phase, not the rollout itself).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STAGE1_DIR = HERE if os.path.exists(os.path.join(HERE, "circuit_hypotheses.py")) else \
    os.path.abspath(os.path.join(HERE, "..", "..", "section2.1", "circuit"))
for p in (HERE, STAGE1_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from circuit_hypotheses import build_hypothesis_space  # noqa: E402
from circuit_generator import inventory_tuple  # noqa: E402

_INDEX: Dict[tuple, Dict[str, int]] = {}


def _theta_index(inv: tuple) -> Dict[str, int]:
    if inv not in _INDEX:
        lookups, _ = build_hypothesis_space(inv)
        _INDEX[inv] = {s: k for k, s in enumerate(lookups)}
    return _INDEX[inv]


def to_stage1_episode(bank_ep: dict, row_idx: int = 0) -> dict:
    """Bank episode -> Stage-1 episode dict (same keys as circuit_hypotheses.load_episodes)."""
    inv = inventory_tuple(bank_ep["components"])
    theta = bank_ep["theta_star"]
    idx = _theta_index(inv).get(theta)
    if idx is None:
        raise ValueError(f"{bank_ep['episode_id']}: theta_star not in H_valid for inventory {inv}")
    return {"row_idx": row_idx, "key": bank_ep["episode_id"], "inventory": inv,
            "theta_star_idx": idx,
            "theta_star": np.array([int(ch) for ch in theta], dtype=np.uint8),
            "avg_reveals": float("nan")}


def load_bank_split(bank_dir: str, split: str = "train") -> List[dict]:
    """All episodes of one split, converted for the Stage-1 harness (row_idx =
    position in the file; the seed convention 10_000 * row_idx + s then applies)."""
    with open(os.path.join(bank_dir, f"{split}.jsonl")) as f:
        raw = [json.loads(line) for line in f if line.strip()]
    return [to_stage1_episode(e, i) for i, e in enumerate(raw)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default=os.path.join(HERE, "data", "circuit_decoding", "episode_bank_main"))
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    from circuit_validation import MODELS, run_episode, solve_turns
    eps = load_bank_split(args.bank, args.split)[: args.n]
    print(f"{len(eps)} episodes from {args.bank}/{args.split}.jsonl")
    for ep in eps:
        line = f"  {ep['key']} inv={ep['inventory']}"
        for m in MODELS:
            traj = run_episode(ep, m, seed=10_000 * ep["row_idx"] + args.seed)
            st = solve_turns(np.array([traj["success"]]), len(traj["interactions"]))[0]
            line += f" | {m}: solved at {st:.0f}"
        print(line)


if __name__ == "__main__":
    main()
