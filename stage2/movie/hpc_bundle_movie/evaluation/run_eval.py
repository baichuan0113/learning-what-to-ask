"""Run the head-to-head: ours (amortized) vs LogisticMAP vs MeanOfLiked.

Every competitor is driven through the identical dialogue loop (harness.py) on
the same mt_puzzles users and seeds, so only the model differs. The official
PABBO (ICLR'25) is evaluated separately via the authors' code (see
evaluation/pabbo_hpc/ and PABBO_OFFICIAL_HOWTO.md) and merged at figure time.

Usage:
    .venv/bin/python evaluation/run_eval.py               # full run -> evaluation/results.json
    .venv/bin/python evaluation/run_eval.py --users 20 --quick

Outputs evaluation/results.json: per-competitor mean metric trajectories,
final-turn metrics with 95% CIs, turns-to-target, and observe latency.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

import harness
from competitors import (OursActive, LogisticMAP, MeanOfLiked)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_JSON = os.path.join(HERE, "results.json")


def ci95(x):
    x = np.asarray(x, dtype=float)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def build(name, seed):
    if name == "ours":
        return OursActive()
    if name == "logistic":
        return LogisticMAP()
    if name == "mean_of_liked":
        return MeanOfLiked()
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=80)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--turns", type=int, default=12)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--target", type=float, default=0.9, help="NDCG@10 target")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.users, args.seeds = 8, 1

    names = ["ours", "logistic", "mean_of_liked"]
    print(f"Loading {args.users} mt_puzzles users ...", flush=True)
    episodes = harness.load_episodes(args.users, sample_seed=0)

    results = {"config": vars(args), "competitors": {}}
    for name in names:
        t0 = time.time()
        # runs[metric] = list over dialogues of [T+1] trajectories
        runs = {m: [] for m in harness.METRICS}
        observe_ms = []
        for u, ep in enumerate(episodes):
            for s in range(args.seeds):
                seed = 10_000 * u + s
                comp = build(name, seed)
                traj = harness.run_dialogue(comp, ep, turns=args.turns,
                                            seed=seed, tau=args.tau)
                for m in harness.METRICS:
                    runs[m].append(traj[m])
                observe_ms.append(traj["observe_ms"])

        n = len(runs["ndcg10"])
        arr = {m: np.array(runs[m]) for m in harness.METRICS}        # (n, T+1)
        # Per-turn mean trajectory (for the convergence figure).
        traj_mean = {m: arr[m].mean(0).tolist() for m in harness.METRICS}
        # Final-turn summary with 95% CI.
        final = {m: {"mean": float(arr[m][:, -1].mean()),
                     "ci95": float(ci95(arr[m][:, -1]))} for m in harness.METRICS}
        # Turns-to-target (first turn NDCG@10 >= target; turns+1 = never).
        reached = []
        for row in arr["ndcg10"]:
            hit = np.where(row >= args.target)[0]
            reached.append(int(hit[0]) if len(hit) else args.turns + 1)
        reached = np.array(reached, dtype=float)

        results["competitors"][name] = {
            "n_dialogues": n,
            "traj_mean": traj_mean,
            "final": final,
            "turns_to_target": {"mean": float(reached.mean()),
                                "median": float(np.median(reached)),
                                "ci95": float(ci95(reached)),
                                "never_frac": float((reached > args.turns).mean())},
            "observe_ms": {"mean": float(np.mean(observe_ms)),
                           "median": float(np.median(observe_ms))},
        }
        print(f"  {name:<14} {n:>4} dialogues  "
              f"final NDCG@10={final['ndcg10']['mean']:.3f}±{final['ndcg10']['ci95']:.3f}  "
              f"regret={final['regret']['mean']:.3f}  "
              f"turns->0.9(med)={np.median(reached):.0f}  "
              f"observe={np.mean(observe_ms):.2f}ms  "
              f"({time.time()-t0:.0f}s)", flush=True)

    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
