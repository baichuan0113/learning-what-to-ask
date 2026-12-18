"""Per-episode -> aggregate metrics, tied/untied-optimum breakdown, paired comparison, exact McNemar
test and bootstrap CIs (movie plan sections 8, 13, 18.3, 18.4; port of circuit evaluation/metrics.py).
Pure numpy + scipy.stats.binomtest."""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

QUESTION_BUDGET = 10
TIE_GROUPS = ["untied_optimum", "tied_optimum"]
IDENTIFIED_THRESHOLD = 0.9


def _mean(xs) -> float:
    xs = list(xs)
    return float(np.mean(xs)) if xs else float("nan")


def tie_group(rec: dict) -> str:
    return "tied_optimum" if int(rec["n_optimal"]) > 1 else "untied_optimum"


def episode_summary(rec: dict) -> dict:
    """Flat per-episode numbers used by every aggregate."""
    turns = rec["turns"]
    assert len(turns) == QUESTION_BUDGET, len(turns)
    d = rec["diagnostics"]
    p_best = [float(x) for x in d["ref_p_best_by_turn"]]
    assert len(p_best) == QUESTION_BUDGET + 1, len(p_best)
    valid = [t for t in turns if t["valid"]]
    return {
        "official_row_idx": rec["official_row_idx"],
        "tie_group": tie_group(rec),
        "success": float(bool(rec["success_at_10"])),
        "top1": float(bool(rec["top1_stage1"])),
        "norm_rank": float(rec["norm_rank"]),
        "norm_regret": float(rec["norm_regret"]),
        "final_parse": float(bool(rec["final_parse_success"])),
        "n_valid": len(valid),
        "n_valid_new": sum(1 for t in valid if not t["repeated"]),
        "n_repeated": sum(1 for t in valid if t["repeated"]),
        "n_invalid": sum(1 for t in turns if not t["valid"]),
        "n_no_preference": sum(1 for t in turns if t["environment_answer"] == "No Preference"),
        "n_truncated": sum(1 for t in turns if t.get("truncated")),
        "distinct_pairs": len({tuple(sorted(t["pair_idx"])) for t in valid}),
        "raw_canonical": [float(bool(t["raw_equals_canonical"])) for t in valid],
        "ref_eig_optimal": [float(bool(x)) for x in d["ref_eig_optimal_by_query"]],
        "ref_eig_regret": [float(x) for x in d["ref_eig_regret_nats_by_query"]],
        "ref_eig_chosen": [float(x) for x in d["ref_eig_chosen_nats_by_query"]],
        "ref_p_best_by_turn": p_best,
        "p_best_final": p_best[-1],
        "identified": float(p_best[-1] >= IDENTIFIED_THRESHOLD),
        "wall_time_s": float(rec.get("wall_time_s", 0.0)),
        # v2 scratchpad diagnostics (None for v1-protocol records)
        "protocol": rec.get("protocol", "v1"),
        "n_belief_ok": sum(1 for t in turns if t.get("belief_ok")),
        "final_belief_ok": _fbool(rec.get("final_belief_ok")),
        "scores_ok": _fbool(rec.get("scores_ok")),
        "recommend_is_argmax_of_scores": _fbool(rec.get("recommend_is_argmax_of_scores")),
        "belief_argmax_is_optimal": _fbool(rec.get("belief_argmax_is_optimal")),
        "arithmetic_error": rec.get("arithmetic_error"),
        "belief_l2_to_ref_final": (d.get("belief_l2_to_ref_by_turn") or [None])[-1],
        "belief_l2_to_truth_final": (d.get("belief_l2_to_truth_by_turn") or [None])[-1],
        "ref_mean_l2_to_truth_final": (d.get("ref_mean_l2_to_truth_by_turn") or [None])[-1],
    }


def _fbool(x):
    return None if x is None else float(bool(x))


def _mean_opt(xs) -> float:
    xs = [float(x) for x in xs if x is not None]
    return float(np.mean(xs)) if xs else float("nan")


def aggregate(records: List[dict]) -> dict:
    S = [episode_summary(r) for r in records]
    n = len(S)
    T = n * QUESTION_BUDGET
    regrets = [x for s in S for x in s["ref_eig_regret"]]
    canon = [x for s in S for x in s["raw_canonical"]]
    return {
        "n_episodes": n,
        "n_tied_optimum": int(sum(s["tie_group"] == "tied_optimum" for s in S)),
        "success_at_10": _mean(s["success"] for s in S),
        "n_success": int(sum(s["success"] for s in S)),
        "top1_stage1": _mean(s["top1"] for s in S),
        "mean_norm_rank": _mean(s["norm_rank"] for s in S),
        "mtp_success_rate_pct": 100.0 * (1.0 - _mean(s["norm_rank"] for s in S)),   # MTP paper Fig. 1 "Success Rate (%)" = 100 (1 - normalised rank)
        "mean_norm_regret": _mean(s["norm_regret"] for s in S),
        "final_parse_rate": _mean(s["final_parse"] for s in S),
        "final_parse_failures": int(sum(1 - s["final_parse"] for s in S)),
        "valid_question_rate": sum(s["n_valid"] for s in S) / T if T else float("nan"),
        "valid_new_question_rate": sum(s["n_valid_new"] for s in S) / T if T else float("nan"),
        "invalid_question_rate": sum(s["n_invalid"] for s in S) / T if T else float("nan"),
        "repeated_question_rate": sum(s["n_repeated"] for s in S) / T if T else float("nan"),
        "no_preference_rate": sum(s["n_no_preference"] for s in S) / T if T else float("nan"),
        "question_parse_failures": int(sum(s["n_invalid"] for s in S)),
        "repeated_questions": int(sum(s["n_repeated"] for s in S)),
        "truncated_question_outputs": int(sum(s["n_truncated"] for s in S)),
        "distinct_pairs_per_episode": _mean(s["distinct_pairs"] for s in S),
        "raw_output_canonical_rate": _mean(canon),
        "ref_eig_optimal_rate": _mean(x for s in S for x in s["ref_eig_optimal"]),
        "mean_ref_eig_regret_nats": _mean(regrets),
        "median_ref_eig_regret_nats": float(np.median(regrets)) if regrets else float("nan"),
        "mean_ref_eig_chosen_nats": _mean(x for s in S for x in s["ref_eig_chosen"]),
        "ref_eig_optimal_rate_by_query": [_mean(s["ref_eig_optimal"][t] for s in S) for t in range(QUESTION_BUDGET)],
        "ref_eig_regret_nats_by_query": [_mean(s["ref_eig_regret"][t] for s in S) for t in range(QUESTION_BUDGET)],
        "ref_p_best_by_turn": [_mean(s["ref_p_best_by_turn"][t] for s in S) for t in range(QUESTION_BUDGET + 1)],
        "ref_p_best_at_10": _mean(s["p_best_final"] for s in S),
        "identified_at_10_rate": _mean(s["identified"] for s in S),
        "mean_episode_wall_time_s": _mean(s["wall_time_s"] for s in S),
        # v2 scratchpad diagnostics (NaN for v1-protocol conditions)
        "protocol": (S[0]["protocol"] if S else None),
        "belief_ok_rate_questions": (sum(s["n_belief_ok"] for s in S) / T) if T and any(s["protocol"] == "v2" for s in S) else float("nan"),
        "final_belief_ok_rate": _mean_opt(s["final_belief_ok"] for s in S),
        "scores_ok_rate": _mean_opt(s["scores_ok"] for s in S),
        "recommend_is_argmax_of_scores_rate": _mean_opt(s["recommend_is_argmax_of_scores"] for s in S),
        "belief_argmax_is_optimal_rate": _mean_opt(s["belief_argmax_is_optimal"] for s in S),
        "mean_arithmetic_error": _mean_opt(s["arithmetic_error"] for s in S),
        "mean_belief_l2_to_ref_final": _mean_opt(s["belief_l2_to_ref_final"] for s in S),
        "mean_belief_l2_to_truth_final": _mean_opt(s["belief_l2_to_truth_final"] for s in S),
        "mean_ref_mean_l2_to_truth_final": _mean_opt(s["ref_mean_l2_to_truth_final"] for s in S),
    }


def by_tie_group(records: List[dict]) -> Dict[str, dict]:
    out = {}
    for g in TIE_GROUPS:
        sub = [r for r in records if tie_group(r) == g]
        if sub:
            out[g] = aggregate(sub)
    out["overall"] = aggregate(records)
    return out


# ---------------------------------------------------------------------------
# paired comparison (plan 18.4): a = reference slot, b = compared slot
# ---------------------------------------------------------------------------
def pair_records(a_recs: List[dict], b_recs: List[dict]) -> List[dict]:
    a = {r["official_row_idx"]: r for r in a_recs}
    b = {r["official_row_idx"]: r for r in b_recs}
    if len(a) != len(a_recs) or len(b) != len(b_recs):
        raise RuntimeError("duplicate official_row_idx in a condition")
    if set(a) != set(b):
        raise RuntimeError(f"row-id mismatch: only-a={sorted(set(a) - set(b))[:5]} only-b={sorted(set(b) - set(a))[:5]}")
    pairs = []
    for i in sorted(a):
        if a[i].get("official_row_sha256") != b[i].get("official_row_sha256") or a[i]["theta_star"] != b[i]["theta_star"]:
            raise RuntimeError(f"official row {i} differs between the two conditions")
        pairs.append({"official_row_idx": i, "tie_group": tie_group(a[i]),
                      "a_success": bool(a[i]["success_at_10"]), "b_success": bool(b[i]["success_at_10"]),
                      "a_norm_rank": float(a[i]["norm_rank"]), "b_norm_rank": float(b[i]["norm_rank"]),
                      "a_norm_regret": float(a[i]["norm_regret"]), "b_norm_regret": float(b[i]["norm_regret"])})
    return pairs


def paired_counts(pairs: List[dict]) -> dict:
    c = {"both_correct": 0, "b_only_correct": 0, "a_only_correct": 0, "both_wrong": 0}
    for p in pairs:
        if p["a_success"] and p["b_success"]:
            c["both_correct"] += 1
        elif p["b_success"]:
            c["b_only_correct"] += 1
        elif p["a_success"]:
            c["a_only_correct"] += 1
        else:
            c["both_wrong"] += 1
    c["n"] = len(pairs)
    return c


def mcnemar_exact(n_b_only: int, n_a_only: int) -> dict:
    """Exact (binomial) two-sided McNemar test on the discordant pairs (scipy.stats.binomtest, p0 = 0.5)."""
    from scipy.stats import binomtest
    b, c = int(n_b_only), int(n_a_only)
    n = b + c
    if n == 0:
        return {"n_b_only": b, "n_a_only": c, "n_discordant": 0, "p_value": 1.0,
                "method": "exact binomial (two-sided), no discordant pairs"}
    p = float(binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue)
    return {"n_b_only": b, "n_a_only": c, "n_discordant": n, "p_value": min(1.0, p),
            "method": "scipy.stats.binomtest exact binomial (two-sided) on discordant pairs, p0 = 0.5"}


def bootstrap_ci(values: Sequence[float], n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Percentile CI of the mean (episode-level resampling)."""
    x = np.asarray(list(values), dtype=float)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"mean": float(x.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "n": int(len(x)), "n_boot": int(n_boot), "seed": int(seed), "level": 1 - alpha}


def paired_bootstrap(pairs: List[dict], n_boot: int = 10_000, seed: int = 0) -> dict:
    """Same resampled episode indices for a, b and their difference (success, norm rank, norm regret)."""
    a_s = np.array([p["a_success"] for p in pairs], dtype=float)
    b_s = np.array([p["b_success"] for p in pairs], dtype=float)
    a_r = np.array([p["a_norm_rank"] for p in pairs], dtype=float)
    b_r = np.array([p["b_norm_rank"] for p in pairs], dtype=float)
    a_g = np.array([p["a_norm_regret"] for p in pairs], dtype=float)
    b_g = np.array([p["b_norm_regret"] for p in pairs], dtype=float)
    return {"a_success": bootstrap_ci(a_s, n_boot, seed), "b_success": bootstrap_ci(b_s, n_boot, seed),
            "success_diff_b_minus_a": bootstrap_ci(b_s - a_s, n_boot, seed),
            "a_norm_rank": bootstrap_ci(a_r, n_boot, seed), "b_norm_rank": bootstrap_ci(b_r, n_boot, seed),
            "norm_rank_diff_b_minus_a": bootstrap_ci(b_r - a_r, n_boot, seed),
            "norm_regret_diff_b_minus_a": bootstrap_ci(b_g - a_g, n_boot, seed)}
