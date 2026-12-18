"""Deterministic replay of a teacher's belief along a recorded master trace (v2 belief scratchpad, plan 2026-09-19).

The frozen Stage-1 teachers (circuit_validation.py, imported, never edited) update their posterior from the recorded
(action, answer) pairs alone: CategoricalELBO.observe is a fixed Adam loop from log q_{t-1}; ExactBayes.observe is exact
filtering.  Replaying interactions[:18] therefore reproduces q_t exactly; the replay is verified against the recorded
per-turn summaries (entropy_bits_by_turn, p_true_by_turn, n_consistent_by_turn) before any belief is written.

    python belief_replay.py --traces-dir data/circuit_decoding/master_traces --teacher elbo_eig --split val --limit 5
"""

from __future__ import annotations

import argparse
import os
import sys
from multiprocessing import Pool
from typing import Dict, List, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from circuit_hypotheses import build_hypothesis_space  # noqa: E402
from circuit_validation import BENCH_TURNS, CategoricalELBO, ExactBayes, entropy_bits  # noqa: E402
from master_trace_schema import TEACHER_MODEL_MAP, iter_jsonl, trace_path  # noqa: E402
from sft_format_v2 import marginals_from_posterior  # noqa: E402

ENTROPY_ATOL = 1e-6
P_TRUE_ATOL = 1e-6
REPLAY_VERSION = "belief_replay_v1"


def replay_beliefs(rec: dict, teacher: str, turns: int = BENCH_TURNS, verify: bool = True) -> Dict[str, object]:
    """Returns {'marginals': (turns+1, 24) float list, 'n_consistent': list, 'checks': dict}."""
    model_name = TEACHER_MODEL_MAP[teacher]
    inv = tuple(int(x) for x in rec["inventory"])
    lookups, pred = build_hypothesis_space(inv)
    theta_idx = lookups.index(rec["theta_star"])
    shadow = ExactBayes(pred)
    model = shadow if model_name == "oracle" else CategoricalELBO(pred)
    marg, n_cons, ent, p_true = [], [], [], []

    def snapshot():
        probs = model.probs
        marg.append(marginals_from_posterior(probs, pred).tolist())
        n_cons.append(int((shadow.w > 0).sum()))
        ent.append(float(entropy_bits(probs)))
        p_true.append(float(probs[theta_idx]))

    snapshot()
    for a, y in rec["interactions"][:turns]:
        if model is not shadow:
            model.observe(int(a), int(y))
        shadow.observe(int(a), int(y))
        snapshot()
    checks = {}
    if verify:
        checks["entropy_max_abs_err"] = float(max(abs(e - r) for e, r in zip(ent, rec["entropy_bits_by_turn"][: turns + 1])))
        checks["p_true_max_abs_err"] = float(max(abs(e - r) for e, r in zip(p_true, rec["p_true_by_turn"][: turns + 1])))
        checks["n_consistent_equal"] = n_cons == [int(x) for x in rec["n_consistent_by_turn"][: turns + 1]]
        checks["map_matches_final_guess"] = None
        if model_name == "oracle" or True:
            # the recorded teacher MAP at 18 must be a hypothesis with maximal probability under the replayed posterior
            probs = model.probs
            k = lookups.index(rec["teacher_final_guess_at_18"])
            checks["map_matches_final_guess"] = bool(probs[k] >= probs.max() - probs.max() * 1e-6)
        checks["ok"] = (checks["entropy_max_abs_err"] <= ENTROPY_ATOL and checks["p_true_max_abs_err"] <= P_TRUE_ATOL
                        and checks["n_consistent_equal"] and checks["map_matches_final_guess"])
    return {"marginals": marg, "n_consistent": n_cons, "checks": checks, "replay_version": REPLAY_VERSION}


def _worker(job: Tuple[dict, str]) -> Dict[str, object]:
    rec, teacher = job
    import torch
    torch.set_num_threads(1)
    out = replay_beliefs(rec, teacher)
    out["episode_id"] = rec["episode_id"]
    return out


def replay_file(trace_file: str, teacher: str, workers: int = 1, limit: int | None = None) -> List[Dict[str, object]]:
    recs = list(iter_jsonl(trace_file))
    if limit is not None:
        recs = recs[:limit]
    jobs = [(r, teacher) for r in recs]
    if workers <= 1:
        return [_worker(j) for j in jobs]
    with Pool(workers) as pool:
        return pool.map(_worker, jobs, chunksize=8)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces-dir", required=True, dest="traces_dir")
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args(argv)
    out = replay_file(trace_path(args.traces_dir, args.split, args.teacher), args.teacher, args.workers, args.limit)
    n_ok = sum(bool(o["checks"]["ok"]) for o in out)
    for o in out[:3]:
        print(o["episode_id"], o["checks"], "final marginals:", [round(x, 2) for x in o["marginals"][-1]])
    print(f"{n_ok}/{len(out)} episodes verified")
    return 0 if n_ok == len(out) else 1


if __name__ == "__main__":
    sys.exit(main())
