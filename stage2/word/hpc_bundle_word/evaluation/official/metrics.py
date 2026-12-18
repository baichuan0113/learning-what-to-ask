"""Per-episode -> aggregate metrics, paired comparisons (attempts: paired bootstrap + Wilcoxon; Success@3/@5: exact McNemar),
bootstrap CIs, cluster bootstrap over vocabularies (word plan D8; port of the movie metrics.py)."""

from __future__ import annotations

import collections
from typing import Dict, List, Sequence

import numpy as np

SUCCESS_KS = (1, 2, 3, 4, 5, 6, 8, 10, 20, 40)
MAX_TURNS = 40
PAIRED_SUCCESS_KS = (3, 5)


def _mean(xs) -> float:
    xs = [float(x) for x in xs]
    return float(np.mean(xs)) if xs else float("nan")


def _mean_opt(xs) -> float:
    xs = [float(x) for x in xs if x is not None]
    return float(np.mean(xs)) if xs else float("nan")


def episode_summary(rec: dict) -> dict:
    turns = rec["turns"]
    valid = [t for t in turns if t["valid"]]
    cand = [t for t in turns if t["candidates_ok"]]
    return {
        "row_idx": rec["row_idx"], "vocab_group_id": rec["vocab_group_id"],
        "solved": float(bool(rec["solved"])), "attempts": float(rec["attempts"]),
        "success_at": {k: float(bool(rec["success_at"][str(k)])) for k in SUCCESS_KS},
        "n_turns": len(turns), "n_valid": len(valid), "n_invalid": len(turns) - len(valid),
        "n_repeated": sum(1 for t in valid if t["repeated"]), "n_truncated": sum(1 for t in turns if t.get("truncated")),
        "n_raw_canonical": sum(1 for t in valid if t["raw_equals_canonical"]),
        "n_cand_tag": sum(1 for t in turns if t["candidates_tag_present"]), "n_cand_ok": len(cand),
        "n_cand_equal": sum(1 for t in cand if t["candidates_equal_exact"]),
        "cand_jaccard": [t["candidates_jaccard"] for t in cand],
        "n_secret_in_cand": sum(1 for t in cand if t["secret_in_candidates"]),
        "n_attempt_in_cand": sum(1 for t in cand if t["attempt_in_candidates"]),
        "n_attempt_in_exact": sum(1 for t in valid if t["attempt_in_exact_set"]),
        "eig_optimal": [float(bool(t["exact_eig_optimal"])) for t in valid if t["exact_eig_optimal"] is not None],
        "eig_regret": [float(t["exact_eig_regret"]) for t in valid if t["exact_eig_regret"] is not None],
        "n_commit_opp": sum(1 for t in turns if t["commit_opportunity"]),
        "n_commit_taken": sum(1 for t in turns if t["commit_opportunity"] and t["commit_taken"]),
        "wall_time_s": float(rec.get("wall_time_s", 0.0)),
        # protocol v2 (letter-level scratchpad) diagnostics; absent (zeros / empty) for v1 records
        "n_v2_turns": sum(1 for t in turns if "v2_format_ok" in t),
        "n_v2_format_ok": sum(1 for t in turns if t.get("v2_format_ok")),
        "n_fb_judged": sum(1 for t in turns if t.get("feedback_line_correct") is not None),
        "n_fb_correct": sum(1 for t in turns if t.get("feedback_line_correct")),
        "check_acc": [float(t["check_verdict_accuracy"]) for t in turns if t.get("check_verdict_accuracy") is not None],
        "check_reason": [float(t["check_reason_exact"]) for t in turns if t.get("check_reason_exact") is not None],
        "n_cover_judged": sum(1 for t in turns if t.get("check_covers_previous") is not None),
        "n_cover": sum(1 for t in turns if t.get("check_covers_previous")),
        "n_okeq_judged": sum(1 for t in turns if t.get("check_ok_equals_candidates") is not None),
        "n_okeq": sum(1 for t in turns if t.get("check_ok_equals_candidates")),
    }


def _ratio(num: float, den: float) -> float:
    return (num / den) if den else float("nan")


def aggregate(records: List[dict]) -> dict:
    S = [episode_summary(r) for r in records]
    n = len(S)
    T = sum(s["n_turns"] for s in S)
    V = sum(s["n_valid"] for s in S)
    C = sum(s["n_cand_ok"] for s in S)
    att = [s["attempts"] for s in S]
    return {
        "n_episodes": n, "solved_rate": _mean(s["solved"] for s in S), "n_solved": int(sum(s["solved"] for s in S)),
        "mean_attempts": _mean(att), "median_attempts": float(np.median(att)) if att else float("nan"),
        "attempts_hist": dict(sorted(collections.Counter(int(a) for a in att).items())),
        "success_at": {str(k): _mean(s["success_at"][k] for s in S) for k in SUCCESS_KS},
        "mean_turns": _mean(s["n_turns"] for s in S),
        "invalid_attempt_rate": (sum(s["n_invalid"] for s in S) / T) if T else float("nan"),
        "repeated_guess_rate": (sum(s["n_repeated"] for s in S) / T) if T else float("nan"),
        "truncated_output_rate": (sum(s["n_truncated"] for s in S) / T) if T else float("nan"),
        "raw_output_canonical_rate": (sum(s["n_raw_canonical"] for s in S) / V) if V else float("nan"),
        "attempt_in_exact_set_rate": (sum(s["n_attempt_in_exact"] for s in S) / V) if V else float("nan"),
        "candidates_tag_rate": (sum(s["n_cand_tag"] for s in S) / T) if T else float("nan"),
        "candidates_parsed_rate": (C / T) if T else float("nan"),
        "candidates_equal_exact_rate": (sum(s["n_cand_equal"] for s in S) / C) if C else float("nan"),
        "candidates_jaccard_mean": _mean(x for s in S for x in s["cand_jaccard"]),
        "secret_in_candidates_rate": (sum(s["n_secret_in_cand"] for s in S) / C) if C else float("nan"),
        "attempt_in_candidates_rate": (sum(s["n_attempt_in_cand"] for s in S) / C) if C else float("nan"),
        "exact_eig_optimal_rate": _mean(x for s in S for x in s["eig_optimal"]),
        "mean_exact_eig_regret_nats": _mean(x for s in S for x in s["eig_regret"]),
        "commit_opportunities": int(sum(s["n_commit_opp"] for s in S)),
        "commit_taken_rate": (sum(s["n_commit_taken"] for s in S) / sum(s["n_commit_opp"] for s in S)) if sum(s["n_commit_opp"] for s in S) else float("nan"),
        "mean_episode_wall_time_s": _mean(s["wall_time_s"] for s in S),
        "v2_turns": int(sum(s["n_v2_turns"] for s in S)),
        "v2_format_ok_rate": _ratio(sum(s["n_v2_format_ok"] for s in S), sum(s["n_v2_turns"] for s in S)),
        "v2_feedback_line_correct_rate": _ratio(sum(s["n_fb_correct"] for s in S), sum(s["n_fb_judged"] for s in S)),
        "v2_check_verdict_accuracy_mean": _mean(x for s in S for x in s["check_acc"]),
        "v2_check_reason_exact_mean": _mean(x for s in S for x in s["check_reason"]),
        "v2_check_covers_previous_rate": _ratio(sum(s["n_cover"] for s in S), sum(s["n_cover_judged"] for s in S)),
        "v2_check_ok_equals_candidates_rate": _ratio(sum(s["n_okeq"] for s in S), sum(s["n_okeq_judged"] for s in S)),
    }


# ---------------------------------------------------------------------------
def pair_records(a_recs: List[dict], b_recs: List[dict]) -> List[dict]:
    a = {r["row_idx"]: r for r in a_recs}
    b = {r["row_idx"]: r for r in b_recs}
    if len(a) != len(a_recs) or len(b) != len(b_recs):
        raise RuntimeError("duplicate row_idx in a condition")
    if set(a) != set(b):
        raise RuntimeError(f"row-id mismatch: only-a={sorted(set(a) - set(b))[:5]} only-b={sorted(set(b) - set(a))[:5]}")
    pairs = []
    for i in sorted(a):
        if a[i]["row_sha256"] != b[i]["row_sha256"]:
            raise RuntimeError(f"row {i} differs between the two conditions")
        pairs.append({"row_idx": i, "vocab_group_id": a[i]["vocab_group_id"], "a_attempts": float(a[i]["attempts"]), "b_attempts": float(b[i]["attempts"]),
                      **{f"a_s{k}": bool(a[i]["success_at"][str(k)]) for k in PAIRED_SUCCESS_KS},
                      **{f"b_s{k}": bool(b[i]["success_at"][str(k)]) for k in PAIRED_SUCCESS_KS}})
    return pairs


def paired_counts(pairs: List[dict], k: int) -> dict:
    c = {"both_correct": 0, "b_only_correct": 0, "a_only_correct": 0, "both_wrong": 0}
    for p in pairs:
        a, b = p[f"a_s{k}"], p[f"b_s{k}"]
        c["both_correct" if a and b else "b_only_correct" if b else "a_only_correct" if a else "both_wrong"] += 1
    c["n"] = len(pairs)
    return c


def mcnemar_exact(n_b_only: int, n_a_only: int) -> dict:
    from scipy.stats import binomtest
    b, c = int(n_b_only), int(n_a_only)
    n = b + c
    if n == 0:
        return {"n_b_only": b, "n_a_only": c, "n_discordant": 0, "p_value": 1.0, "method": "exact binomial (two-sided), no discordant pairs"}
    p = float(binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue)
    return {"n_b_only": b, "n_a_only": c, "n_discordant": n, "p_value": min(1.0, p), "method": "scipy.stats.binomtest exact binomial (two-sided) on discordant pairs"}


def wilcoxon_attempts(diff: Sequence[float]) -> dict:
    d = np.asarray(list(diff), dtype=float)
    nz = d[d != 0]
    if len(nz) == 0:
        return {"p_value": 1.0, "n_nonzero": 0, "method": "wilcoxon signed-rank (all differences zero)"}
    from scipy.stats import wilcoxon
    try:
        p = float(wilcoxon(nz, alternative="two-sided").pvalue)
    except ValueError:
        p = 1.0
    return {"p_value": p, "n_nonzero": int(len(nz)), "method": "scipy.stats.wilcoxon two-sided on non-zero paired differences"}


def bootstrap_ci(values: Sequence[float], n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05) -> dict:
    x = np.asarray(list(values), dtype=float)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"mean": float(x.mean()), "ci_low": float(lo), "ci_high": float(hi), "n": int(len(x)), "n_boot": int(n_boot), "seed": int(seed), "level": 1 - alpha}


def cluster_bootstrap_ci(values: Sequence[float], groups: Sequence[str], n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Resample whole vocabularies (clusters) with replacement; CI of the mean."""
    x = np.asarray(list(values), dtype=float)
    g = np.asarray(list(groups))
    ids = sorted(set(g))
    members = [np.flatnonzero(g == i) for i in ids]
    rng = np.random.RandomState(seed)
    means = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.randint(0, len(ids), size=len(ids))
        sel = np.concatenate([members[p] for p in pick])
        means[b] = x[sel].mean()
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"mean": float(x.mean()), "ci_low": float(lo), "ci_high": float(hi), "n_clusters": len(ids), "n_boot": int(n_boot), "seed": int(seed)}


def paired_bootstrap(pairs: List[dict], n_boot: int = 10_000, seed: int = 0) -> dict:
    a = np.array([p["a_attempts"] for p in pairs])
    b = np.array([p["b_attempts"] for p in pairs])
    out = {"a_attempts": bootstrap_ci(a, n_boot, seed), "b_attempts": bootstrap_ci(b, n_boot, seed),
           "attempts_diff_b_minus_a": bootstrap_ci(b - a, n_boot, seed),
           "attempts_diff_cluster_ci": cluster_bootstrap_ci(b - a, [p["vocab_group_id"] for p in pairs], min(n_boot, 2000), seed)}
    for k in PAIRED_SUCCESS_KS:
        sa = np.array([float(p[f"a_s{k}"]) for p in pairs])
        sb = np.array([float(p[f"b_s{k}"]) for p in pairs])
        out[f"success_at_{k}_diff_b_minus_a"] = bootstrap_ci(sb - sa, n_boot, seed)
    return out


def compare_pair(a_recs: List[dict], b_recs: List[dict], n_boot: int, seed: int) -> dict:
    pairs = pair_records(a_recs, b_recs)
    d = [p["b_attempts"] - p["a_attempts"] for p in pairs]
    out = {"n_pairs": len(pairs), "attempts": {"b_fewer": int(sum(x < 0 for x in d)), "b_more": int(sum(x > 0 for x in d)), "tie": int(sum(x == 0 for x in d)),
                                               "wilcoxon": wilcoxon_attempts(d)},
           "bootstrap": paired_bootstrap(pairs, n_boot, seed), "success": {}}
    for k in PAIRED_SUCCESS_KS:
        c = paired_counts(pairs, k)
        out["success"][str(k)] = {"counts": c, "mcnemar_exact": mcnemar_exact(c["b_only_correct"], c["a_only_correct"])}
    return out
