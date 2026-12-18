"""Per-episode -> aggregate metrics, per-inventory breakdown, paired comparison,
exact McNemar test and bootstrap CIs (plan sections 10-18).  Pure numpy."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence

import numpy as np

INVENTORIES = ["3/3/0", "3/3/1", "1/5/2"]
QUERY_BUDGET = 18


def _mean(xs) -> float:
    xs = list(xs)
    return float(np.mean(xs)) if xs else float("nan")


def episode_summary(rec: dict) -> dict:
    """Flat per-episode numbers used by every aggregate."""
    turns = rec["turns"]
    assert len(turns) == QUERY_BUDGET, len(turns)
    n_valid_new = sum(1 for t in turns if t["valid"] and not t["repeated"])
    n_rep = sum(1 for t in turns if t["valid"] and t["repeated"])
    n_inv = sum(1 for t in turns if not t["valid"])
    return {
        "official_row_idx": rec["official_row_idx"],
        "inventory": f"{rec['inventory'][0]}/{rec['inventory'][1]}/{rec['inventory'][2]}",
        "success": float(bool(rec["success_at_18"])),
        "bit_acc": float(rec["bit_accuracy_at_18"]),
        "final_parse": float(bool(rec["final_parse_success"])),
        "n_valid_new": n_valid_new, "n_repeated": n_rep, "n_invalid": n_inv,
        "unique_valid_queries": len({t["action_id"] for t in turns if t["valid"]}),
        "eig_optimal": [float(bool(t["eig_optimal"])) for t in turns],
        "eig_regret": [float(t["eig_regret"]) for t in turns],
        "eig_selected": [float(t["exact_selected_eig"]) for t in turns],
        "version_space_final": rec.get("version_space_size_final"),
    }


def aggregate(records: List[dict]) -> dict:
    S = [episode_summary(r) for r in records]
    n = len(S)
    T = n * QUERY_BUDGET
    regrets = [x for s in S for x in s["eig_regret"]]
    out = {
        "n_episodes": n,
        "success_at_18": _mean(s["success"] for s in S),
        "n_success": int(sum(s["success"] for s in S)),
        "bit_accuracy_at_18": _mean(s["bit_acc"] for s in S),
        "final_parse_success_rate": _mean(s["final_parse"] for s in S),
        "final_parse_failures": int(sum(1 - s["final_parse"] for s in S)),
        "valid_query_rate": sum(s["n_valid_new"] for s in S) / T if T else float("nan"),
        "invalid_query_rate": sum(s["n_invalid"] for s in S) / T if T else float("nan"),
        "repeated_query_rate": sum(s["n_repeated"] for s in S) / T if T else float("nan"),
        "query_parse_failures": int(sum(s["n_invalid"] for s in S)),
        "repeated_queries": int(sum(s["n_repeated"] for s in S)),
        "unique_valid_queries_per_episode": _mean(s["unique_valid_queries"] for s in S),
        "eig_optimal_rate": _mean(x for s in S for x in s["eig_optimal"]),
        "mean_eig_regret": _mean(regrets),
        "median_eig_regret": float(np.median(regrets)) if regrets else float("nan"),
        "mean_selected_eig": _mean(x for s in S for x in s["eig_selected"]),
        "eig_optimal_rate_by_turn": [_mean(s["eig_optimal"][t] for s in S) for t in range(QUERY_BUDGET)],
        "eig_regret_by_turn": [_mean(s["eig_regret"][t] for s in S) for t in range(QUERY_BUDGET)],
        "identified_at_18_rate": _mean(float(s["version_space_final"] == 1) for s in S
                                       if s["version_space_final"] is not None),
    }
    return out


def per_inventory(records: List[dict]) -> Dict[str, dict]:
    out = {}
    for inv in INVENTORIES:
        sub = [r for r in records if f"{r['inventory'][0]}/{r['inventory'][1]}/{r['inventory'][2]}" == inv]
        if sub:
            out[inv] = aggregate(sub)
    out["overall"] = aggregate(records)
    return out


# ---------------------------------------------------------------------------
# paired comparison (section 16-17)
# ---------------------------------------------------------------------------
def pair_records(base: List[dict], student: List[dict]) -> List[dict]:
    b = {r["official_row_idx"]: r for r in base}
    s = {r["official_row_idx"]: r for r in student}
    if set(b) != set(s):
        raise RuntimeError(f"row-id mismatch: only-base={sorted(set(b) - set(s))[:5]} "
                           f"only-student={sorted(set(s) - set(b))[:5]}")
    if len(b) != len(base) or len(s) != len(student):
        raise RuntimeError("duplicate official_row_idx in a condition")
    pairs = []
    for i in sorted(b):
        assert b[i]["theta_star"] == s[i]["theta_star"], i
        pairs.append({"official_row_idx": i, "inventory": b[i]["inventory"],
                      "base_success": bool(b[i]["success_at_18"]), "student_success": bool(s[i]["success_at_18"]),
                      "base_bit_acc": float(b[i]["bit_accuracy_at_18"]),
                      "student_bit_acc": float(s[i]["bit_accuracy_at_18"])})
    return pairs


def paired_counts(pairs: List[dict]) -> dict:
    c = {"both_correct": 0, "student_only_correct": 0, "base_only_correct": 0, "both_wrong": 0}
    for p in pairs:
        if p["base_success"] and p["student_success"]:
            c["both_correct"] += 1
        elif p["student_success"]:
            c["student_only_correct"] += 1
        elif p["base_success"]:
            c["base_only_correct"] += 1
        else:
            c["both_wrong"] += 1
    c["n"] = len(pairs)
    return c


def mcnemar_exact(n_student_only: int, n_base_only: int) -> dict:
    """Exact (binomial) two-sided McNemar test on the discordant pairs."""
    b, c = int(n_student_only), int(n_base_only)
    n = b + c
    if n == 0:
        return {"n_student_only": b, "n_base_only": c, "n_discordant": 0, "p_value": 1.0,
                "method": "exact binomial (two-sided), no discordant pairs"}
    k = min(b, c)
    cdf = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    p = min(1.0, 2.0 * cdf)
    return {"n_student_only": b, "n_base_only": c, "n_discordant": n, "p_value": float(p),
            "method": "exact binomial (two-sided) on discordant pairs, p0 = 0.5"}


def bootstrap_ci(values: Sequence[float], n_boot: int = 10_000, seed: int = 0,
                 alpha: float = 0.05) -> dict:
    """Percentile CI of the mean (episode-level resampling)."""
    x = np.asarray(list(values), dtype=float)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"mean": float(x.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "n": int(len(x)), "n_boot": int(n_boot), "seed": int(seed), "level": 1 - alpha}


def paired_bootstrap(pairs: List[dict], n_boot: int = 10_000, seed: int = 0) -> dict:
    """Same resampled episode indices for base, student and their difference."""
    bs = np.array([p["base_success"] for p in pairs], dtype=float)
    ss = np.array([p["student_success"] for p in pairs], dtype=float)
    bb = np.array([p["base_bit_acc"] for p in pairs], dtype=float)
    sb = np.array([p["student_bit_acc"] for p in pairs], dtype=float)
    out = {"base_success": bootstrap_ci(bs, n_boot, seed), "student_success": bootstrap_ci(ss, n_boot, seed),
           "success_diff_student_minus_base": bootstrap_ci(ss - bs, n_boot, seed),
           "base_bit_accuracy": bootstrap_ci(bb, n_boot, seed), "student_bit_accuracy": bootstrap_ci(sb, n_boot, seed),
           "bit_accuracy_diff_student_minus_base": bootstrap_ci(sb - bb, n_boot, seed)}
    return out
