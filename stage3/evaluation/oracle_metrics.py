"""Stage-3 Level-1 metrics from finished evaluation directories (stage3 plan rev 2, section 10) + retention (section 10) +
cross-run pairing by official row.  Pure post-processing of the per-condition trajectories.jsonl files; no model.

    python stage3/evaluation/oracle_metrics.py --task word --run <eval dir> [--run <eval dir> ...] [--out <json>] [--md <md>]

Per condition of each run:
* circuit: eig_regret (mean over valid queries), eig_optimal_rate, identified_at_18 (version space == 1 after the 18 queries),
           valid / repeat / foreign-tag rates, success_at_18, bit_accuracy;
* movie:   ref_eig_regret (nats), ref_eig_optimal_rate, identified_at_10 (reference posterior mass on the true best >= 0.9),
           ref_p_best_at_10, valid / repeat / foreign-tag rates, success_at_10, norm_rank;
* word:    exact_eig_regret (nats, valid attempts among unguessed words), exact_eig_optimal, attempt_in_exact_set,
           isolated_by_k (k = 2, 3: solved by attempt k OR the exact consistent set after the k-th feedback is {secret}),
           valid / repeat / foreign-tag rates, mean_attempts, success_at_3.
Retention for a (base, cross, in_domain) triple: higher-is-better (S_cross - S_base) / (S_in - S_base); lower-is-better
(S_base - S_cross) / (S_base - S_in); a zero denominator gives None."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional

import numpy as np

HIGHER = {"circuit": ("success_at_18", "bit_accuracy", "eig_optimal_rate", "identified_at_18", "valid_rate"),
          "movie": ("success_at_10", "ref_eig_optimal_rate", "identified_at_10", "ref_p_best_at_10", "valid_rate"),
          "word": ("success_at_3", "exact_eig_optimal", "attempt_in_exact_set", "isolated_by_2", "isolated_by_3", "valid_rate")}
LOWER = {"circuit": ("eig_regret", "repeat_rate"), "movie": ("ref_eig_regret", "norm_rank", "repeat_rate"), "word": ("mean_attempts", "exact_eig_regret", "repeat_rate")}


def read_jsonl(path: str) -> List[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def _mean(xs) -> Optional[float]:
    xs = [float(x) for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def _foreign_rate(turns) -> Optional[float]:
    vals = [t.get("s3_had_foreign") for t in turns]
    return _mean([bool(v) for v in vals]) if any(v is not None for v in vals) else None


def per_episode(task: str, r: dict) -> dict:
    """Per-episode Level-1 values (episode-level means over turns where a rate is per-turn)."""
    turns = r["turns"]
    if task == "circuit":
        valid = [t for t in turns if t["valid"] and not t["repeated"]]
        return {"row": r["official_row_idx"], "success_at_18": float(bool(r["success_at_18"])), "bit_accuracy": float(r["bit_accuracy_at_18"]),
                "eig_regret": _mean(t["eig_regret"] for t in turns), "eig_optimal_rate": _mean(float(bool(t["eig_optimal"])) for t in turns),
                "identified_at_18": float(r.get("version_space_size_final") == 1), "valid_rate": len(valid) / len(turns),
                "repeat_rate": _mean(float(t["valid"] and t["repeated"]) for t in turns), "foreign_rate": _foreign_rate(turns)}
    if task == "movie":
        d = r["diagnostics"]
        return {"row": r["official_row_idx"], "success_at_10": float(bool(r["success_at_10"])), "norm_rank": float(r["norm_rank"]),
                "ref_eig_regret": _mean(d["ref_eig_regret_nats_by_query"]), "ref_eig_optimal_rate": _mean(float(bool(x)) for x in d["ref_eig_optimal_by_query"]),
                "identified_at_10": float(d["ref_p_best_by_turn"][-1] >= 0.9), "ref_p_best_at_10": float(d["ref_p_best_by_turn"][-1]),
                "valid_rate": _mean(float(t["valid"]) for t in turns), "repeat_rate": _mean(float(t["repeated"]) for t in turns), "foreign_rate": _foreign_rate(turns)}
    # word: isolated_by_k = solved within k OR exact set after the k-th feedback == {secret} (the k-th feedback's exact set is
    # exact_set_before of turn k+1 when it exists; when the episode ended at turn k it was solved)
    solved, att = bool(r["solved"]), int(r["attempts"])
    vocab_secret_idx = None
    for t in turns:
        if t.get("valid") and t.get("solved"):
            vocab_secret_idx = None                       # not needed: solved
    def isolated(k):
        if solved and att <= k:
            return 1.0
        if len(turns) > k:
            es = turns[k]["exact_set_before"]
            return float(len(es) == 1)                     # the only consistent word is the secret by construction
        return 0.0
    valid_turns = [t for t in turns if t["valid"]]
    return {"row": r["row_idx"], "mean_attempts": float(att), "success_at_3": float(bool(r["success_at"]["3"])),
            "exact_eig_regret": _mean(t["exact_eig_regret"] for t in turns), "exact_eig_optimal": _mean(float(bool(t["exact_eig_optimal"])) for t in turns if t.get("exact_eig_optimal") is not None),
            "attempt_in_exact_set": _mean(float(bool(t["attempt_in_exact_set"])) for t in valid_turns),
            "isolated_by_2": isolated(2), "isolated_by_3": isolated(3), "valid_rate": len(valid_turns) / len(turns),
            "repeat_rate": _mean(float(t["repeated"]) for t in turns), "foreign_rate": _foreign_rate(turns)}


def condition_summary(task: str, run_dir: str, condition: str) -> dict:
    recs = read_jsonl(os.path.join(run_dir, condition, "trajectories.jsonl"))
    eps = [per_episode(task, r) for r in recs]
    keys = [k for k in eps[0] if k != "row"]
    out = {k: _mean(e[k] for e in eps) for k in keys}
    out["n"] = len(eps)
    out["rows"] = sorted(e["row"] for e in eps)
    return out, eps


def retention(task: str, metric: str, base: float, cross: float, indom: float) -> Optional[float]:
    if any(v is None for v in (base, cross, indom)):
        return None
    if metric in LOWER[task]:
        den = base - indom
        return None if abs(den) < 1e-12 else (base - cross) / den
    den = indom - base
    return None if abs(den) < 1e-12 else (cross - base) / den


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["circuit", "movie", "word"])
    ap.add_argument("--run", action="append", required=True, help="evaluation output dir (repeatable)")
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--md", default=None)
    ap.add_argument("--retention", nargs=3, metavar=("BASE", "CROSS", "IN_DOMAIN"), default=None, help="condition names (dir:cond) for the retention row")
    args = ap.parse_args(argv)
    table: Dict[str, dict] = {}
    for rd in args.run:
        conds = args.conditions or [c for c in sorted(os.listdir(rd)) if os.path.exists(os.path.join(rd, c, "trajectories.jsonl"))]
        for c in conds:
            if not os.path.exists(os.path.join(rd, c, "trajectories.jsonl")):
                continue
            s, _ = condition_summary(args.task, rd, c)
            table[f"{os.path.basename(os.path.normpath(rd))}:{c}"] = s
    keys = list(HIGHER[args.task]) + list(LOWER[args.task]) + ["foreign_rate", "n"]
    L = [f"# Level-1 (policy) metrics — {args.task}", "", "| Condition | " + " | ".join(keys) + " |", "|---|" + "---:|" * len(keys)]
    for name, s in table.items():
        L.append(f"| {name} | " + " | ".join(("n/a" if s.get(k) is None else (f"{s[k]:.3f}" if isinstance(s[k], float) else str(s[k]))) for k in keys) + " |")
    if args.retention:
        b, c, i = args.retention
        L += ["", f"| Retention ({c} vs base {b}, in-domain {i}) | " + " | ".join(
            ("n/a" if retention(args.task, k, table[b].get(k), table[c].get(k), table[i].get(k)) is None else f"{retention(args.task, k, table[b][k], table[c][k], table[i][k]):.3f}")
            for k in keys if k not in ("foreign_rate", "n")) + " |"]
    text = "\n".join(L)
    print(text)
    if args.out:
        json.dump({"task": args.task, "conditions": table}, open(args.out, "w"), indent=1)
    if args.md:
        open(args.md, "w").write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
