"""Per-episode -> aggregate metrics for the v2 evaluator: the frozen v1 metrics (evaluation/metrics.py, imported) plus
belief diagnostics for v2-protocol conditions (belief parse rates, mean absolute error to the exact posterior
marginals, guess/belief consistency).  Paired comparison, McNemar and bootstrap are the v1 functions unchanged."""

from __future__ import annotations

import os
import sys
from typing import Dict, List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.abspath(os.path.join(HERE, ".."))
for p in (EVAL_DIR,):
    if p not in sys.path:
        sys.path.insert(0, p)

import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("metrics_v1", os.path.join(EVAL_DIR, "metrics.py"))
metrics_v1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(metrics_v1)

INVENTORIES = metrics_v1.INVENTORIES
QUERY_BUDGET = metrics_v1.QUERY_BUDGET
bootstrap_ci = metrics_v1.bootstrap_ci
mcnemar_exact = metrics_v1.mcnemar_exact
pair_records = metrics_v1.pair_records
paired_bootstrap = metrics_v1.paired_bootstrap
paired_counts = metrics_v1.paired_counts
episode_summary = metrics_v1.episode_summary


def _mean(xs) -> float:
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else float("nan")


def belief_summary(rec: dict) -> dict:
    turns = rec["turns"]
    if not any("belief_ok" in t for t in turns):
        return {}
    return {"belief_ok_rate_queries": _mean(float(bool(t.get("belief_ok"))) for t in turns),
            "belief_mae_queries": _mean(t.get("belief_mae_exact") for t in turns),
            "final_belief_ok": float(bool(rec.get("final_belief_ok"))),
            "final_belief_mae": rec.get("final_belief_mae_exact"),
            "guess_consistent": (None if rec.get("guess_consistent_with_belief") is None else float(bool(rec.get("guess_consistent_with_belief")))),
            "truncated_turns": sum(1 for t in turns if t.get("truncated"))}


def aggregate(records: List[dict]) -> dict:
    out = metrics_v1.aggregate(records)
    B = [belief_summary(r) for r in records]
    if any(B):
        B = [b for b in B if b]
        out.update({"belief_ok_rate_queries": _mean(b["belief_ok_rate_queries"] for b in B),
                    "mean_belief_mae_queries": _mean(b["belief_mae_queries"] for b in B),
                    "final_belief_ok_rate": _mean(b["final_belief_ok"] for b in B),
                    "mean_final_belief_mae": _mean(b["final_belief_mae"] for b in B),
                    "guess_consistent_with_belief_rate": _mean(b["guess_consistent"] for b in B),
                    "truncated_turn_rate": _mean(b["truncated_turns"] / QUERY_BUDGET for b in B)})
    return out


def per_inventory(records: List[dict]) -> Dict[str, dict]:
    out = {}
    for inv in INVENTORIES:
        sub = [r for r in records if f"{r['inventory'][0]}/{r['inventory'][1]}/{r['inventory'][2]}" == inv]
        if sub:
            out[inv] = aggregate(sub)
    out["overall"] = aggregate(records)
    return out
