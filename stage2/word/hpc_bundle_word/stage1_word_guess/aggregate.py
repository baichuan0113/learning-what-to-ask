"""Aggregate the three methods' episode records (plan sections 15-19, 24).

    python stage1_word_guess/aggregate.py --root results/word_guess --out results/word_guess/summary

Episode = primary unit: a stochastic method's metric is first averaged over its seeds per episode, then the 400
episode-level values are aggregated (mean ± SEM, median, Success@k with bootstrap 95% CIs).  Paired statistics
(Random - EIG attempts saved; ELBO+EIG - Exact): paired bootstrap CI (10 000, seed 0), Wilcoxon signed-rank, and a
cluster bootstrap over the 10 vocabulary groups.  Deterministic methods are checked to be seed-invariant.
Outputs: summary.csv / summary.json / per_episode.csv / per_vocab.csv / paired_stats.json / solve_curve.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from typing import Dict, List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

METHODS = ["elbo_eig", "elbo_random", "exact_eig"]
DISPLAY = {"elbo_eig": "ELBO + EIG", "elbo_random": "ELBO + Random", "exact_eig": "Exact Bayes + EIG"}
MAX_TURNS = 40
SUCCESS_AT = (1, 2, 3, 4, 5, 10, 40)
N_BOOT, BOOT_SEED = 10_000, 0


def read_jsonl(path: str) -> List[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def load_runs(root: str) -> Dict[str, List[dict]]:
    runs = {}
    for m in METHODS:
        p = os.path.join(root, m, "episodes.jsonl")
        if os.path.exists(p):
            runs[m] = read_jsonl(p)
    if not runs:
        raise RuntimeError(f"no episodes.jsonl under {root}")
    return runs


def per_episode_table(recs: List[dict]) -> Dict[int, dict]:
    """episode_id -> {attempts (mean over seeds), solved rate, success@k, seeds, commit rate, first guesses, ...}."""
    by_ep: Dict[int, List[dict]] = defaultdict(list)
    for r in recs:
        by_ep[r["episode_id"]].append(r)
    out = {}
    for ep, rs in by_ep.items():
        att = np.array([r["attempts"] if r["solved"] else r["max_turns"] for r in rs], dtype=float)   # unsolved counts as max_turns
        row = {"episode_id": ep, "key": rs[0]["key"], "vocab_group_id": rs[0]["vocab_group_id"], "secret_word": rs[0]["secret_word"],
               "n_seeds": len(rs), "attempts": float(att.mean()), "solved": float(np.mean([r["solved"] for r in rs])),
               "first_guess": rs[0]["first_guess"], "first_guess_distinct": len({r["first_guess"] for r in rs}),
               "seed_invariant": len({tuple(t["guess"] for t in r["turns"]) for r in rs}) == 1,
               "commit_rate": float(np.mean([r["commit_turn"] is not None for r in rs])),
               "elbo_max_kl": max([r["elbo_max_kl_to_analytic"] for r in rs if r.get("elbo_max_kl_to_analytic") is not None], default=None)}
        for k in SUCCESS_AT:
            row[f"success@{k}"] = float(np.mean([(r["solved"] and r["attempts"] <= k) for r in rs]))
        out[ep] = row
    return out


def bootstrap_mean_ci(x: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED):
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def cluster_bootstrap_mean_ci(x: np.ndarray, groups: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED):
    """Resample the 10 vocabulary groups with replacement (cluster bootstrap of the mean)."""
    rng = np.random.RandomState(seed)
    gids = np.unique(groups)
    by = {g: x[groups == g] for g in gids}
    means = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.choice(gids, size=len(gids), replace=True)
        means[b] = np.concatenate([by[g] for g in pick]).mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize_method(tab: Dict[int, dict]) -> dict:
    eps = sorted(tab)
    att = np.array([tab[e]["attempts"] for e in eps])
    groups = np.array([tab[e]["vocab_group_id"] for e in eps])
    s = {"n_episodes": len(eps), "n_seeds": int(np.mean([tab[e]["n_seeds"] for e in eps])),
         "mean_attempts": float(att.mean()), "sem_attempts": float(att.std(ddof=1) / np.sqrt(len(att))),
         "median_attempts": float(np.median(att)), "attempts_ci95": list(bootstrap_mean_ci(att)),
         "attempts_cluster_ci95": list(cluster_bootstrap_mean_ci(att, groups)),
         "seed_invariant_all_episodes": bool(all(tab[e]["seed_invariant"] for e in eps)),
         "commit_rate": float(np.mean([tab[e]["commit_rate"] for e in eps])),
         "elbo_max_kl_to_analytic": max([tab[e]["elbo_max_kl"] for e in eps if tab[e]["elbo_max_kl"] is not None], default=None)}
    for k in SUCCESS_AT:
        v = np.array([tab[e][f"success@{k}"] for e in eps])
        s[f"success@{k}"] = float(v.mean())
        s[f"success@{k}_ci95"] = list(bootstrap_mean_ci(v))
    return s


def solve_curve(tab: Dict[int, dict], recs: List[dict]) -> List[float]:
    """S(k) = P(T_solve <= k), k = 1..40 (seed-averaged per episode, then averaged over episodes)."""
    by_ep = defaultdict(list)
    for r in recs:
        by_ep[r["episode_id"]].append(r)
    curve = []
    for k in range(1, MAX_TURNS + 1):
        curve.append(float(np.mean([np.mean([(r["solved"] and r["attempts"] <= k) for r in rs]) for rs in by_ep.values()])))
    return curve


def paired(tab_b: Dict[int, dict], tab_a: Dict[int, dict], label: str) -> dict:
    """diff = attempts_A - attempts_B (positive = B saves attempts), episode-paired."""
    from scipy.stats import wilcoxon
    eps = sorted(set(tab_a) & set(tab_b))
    a = np.array([tab_a[e]["attempts"] for e in eps])
    b = np.array([tab_b[e]["attempts"] for e in eps])
    groups = np.array([tab_a[e]["vocab_group_id"] for e in eps])
    d = a - b
    res = {"label": label, "n": len(eps), "mean_diff": float(d.mean()), "sem_diff": float(d.std(ddof=1) / np.sqrt(len(d))),
           "diff_ci95_paired_bootstrap": list(bootstrap_mean_ci(d)), "diff_ci95_cluster_bootstrap": list(cluster_bootstrap_mean_ci(d, groups)),
           "n_b_better": int((d > 0).sum()), "n_a_better": int((d < 0).sum()), "n_tie": int((d == 0).sum())}
    nz = d[d != 0]
    if len(nz) >= 10:
        w = wilcoxon(d, zero_method="wilcox", alternative="two-sided")
        res["wilcoxon"] = {"statistic": float(w.statistic), "p_value": float(w.pvalue), "n_nonzero": int(len(nz))}
    else:
        res["wilcoxon"] = {"statistic": None, "p_value": None, "n_nonzero": int(len(nz)), "note": "fewer than 10 non-zero differences"}
    return res


def per_vocab(tabs: Dict[str, Dict[int, dict]]) -> List[dict]:
    gids = sorted({row["vocab_group_id"] for tab in tabs.values() for row in tab.values()})
    out = []
    for g in gids:
        row = {"vocab_group_id": g}
        for m, tab in tabs.items():
            rows = [r for r in tab.values() if r["vocab_group_id"] == g]
            row[f"n_{m}"] = len(rows)
            row[f"mean_attempts_{m}"] = float(np.mean([r["attempts"] for r in rows]))
            row[f"success3_{m}"] = float(np.mean([r["success@3"] for r in rows]))
            row[f"success5_{m}"] = float(np.mean([r["success@5"] for r in rows]))
            firsts = {r["first_guess"] for r in rows}
            row[f"first_guess_{m}"] = next(iter(firsts)) if len(firsts) == 1 else f"({len(firsts)} distinct)"
        out.append(row)
    return out


def write_csv(path: str, rows: List[dict]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})


def build(root: str, out: str) -> dict:
    runs = load_runs(root)
    os.makedirs(out, exist_ok=True)
    tabs = {m: per_episode_table(recs) for m, recs in runs.items()}
    summary = {"methods": list(runs), "display": {m: DISPLAY[m] for m in runs}, "per_method": {m: summarize_method(t) for m, t in tabs.items()},
               "solve_curve": {m: solve_curve(tabs[m], runs[m]) for m in runs}, "n_boot": N_BOOT, "boot_seed": BOOT_SEED,
               "unsolved_attempts_rule": "unsolved episodes count as max_turns (40) attempts"}
    for m in ("elbo_eig", "exact_eig"):
        if m in tabs and not summary["per_method"][m]["seed_invariant_all_episodes"]:
            summary.setdefault("warnings", []).append(f"{m} is not seed-invariant on every episode")
    stats = {}
    if "elbo_random" in tabs and "elbo_eig" in tabs:
        stats["random_minus_elbo_eig"] = paired(tabs["elbo_eig"], tabs["elbo_random"], "attempts(ELBO+Random) - attempts(ELBO+EIG): positive = EIG saves attempts")
    if "exact_eig" in tabs and "elbo_eig" in tabs:
        stats["elbo_eig_minus_exact"] = paired(tabs["exact_eig"], tabs["elbo_eig"], "attempts(ELBO+EIG) - attempts(Exact Bayes+EIG): positive = ELBO needs more")
    if "elbo_random" in tabs and "exact_eig" in tabs:
        stats["random_minus_exact"] = paired(tabs["exact_eig"], tabs["elbo_random"], "attempts(ELBO+Random) - attempts(Exact Bayes+EIG)")
    summary["paired"] = stats
    # files
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    rows = []
    for metric in ["mean_attempts", "sem_attempts", "median_attempts"] + [f"success@{k}" for k in SUCCESS_AT] + ["commit_rate", "elbo_max_kl_to_analytic", "seed_invariant_all_episodes"]:
        rows.append({"metric": metric, **{m: summary["per_method"][m].get(metric) for m in runs}})
    write_csv(os.path.join(out, "summary.csv"), rows)
    ep_rows = []
    for ep in sorted(set().union(*[set(t) for t in tabs.values()])):
        base = next(t[ep] for t in tabs.values() if ep in t)
        row = {"episode_id": ep, "key": base["key"], "vocab_group_id": base["vocab_group_id"], "secret_word": base["secret_word"]}
        for m, t in tabs.items():
            if ep in t:
                row[f"attempts_{m}"] = t[ep]["attempts"]
                row[f"success3_{m}"] = t[ep]["success@3"]
                row[f"success5_{m}"] = t[ep]["success@5"]
                row[f"first_guess_{m}"] = t[ep]["first_guess"]
        ep_rows.append(row)
    write_csv(os.path.join(out, "per_episode.csv"), ep_rows)
    write_csv(os.path.join(out, "per_vocab.csv"), per_vocab(tabs))
    with open(os.path.join(out, "paired_stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    write_csv(os.path.join(out, "solve_curve.csv"), [{"k": k + 1, **{m: summary["solve_curve"][m][k] for m in runs}} for k in range(MAX_TURNS)])
    return summary


def render_text(summary: dict) -> str:
    ms = summary["methods"]
    L = [f"{'metric':<28}" + "".join(f"{DISPLAY[m]:>20}" for m in ms)]
    pm = summary["per_method"]
    L.append(f"{'Mean attempts ↓':<28}" + "".join(f"{pm[m]['mean_attempts']:>14.3f}±{pm[m]['sem_attempts']:.3f}" for m in ms))
    L.append(f"{'Median attempts ↓':<28}" + "".join(f"{pm[m]['median_attempts']:>20.1f}" for m in ms))
    for k in (3, 5, 40):
        L.append(f"{'Success@%d ↑' % k:<28}" + "".join(f"{pm[m]['success@%d' % k]:>20.3f}" for m in ms))
    L.append(f"{'Commit-rule rate':<28}" + "".join(f"{pm[m]['commit_rate']:>20.3f}" for m in ms))
    for k, v in summary["paired"].items():
        w = v["wilcoxon"]
        L.append(f"{k}: mean diff {v['mean_diff']:+.3f} [{v['diff_ci95_paired_bootstrap'][0]:+.3f}, {v['diff_ci95_paired_bootstrap'][1]:+.3f}] "
                 f"(cluster CI [{v['diff_ci95_cluster_bootstrap'][0]:+.3f}, {v['diff_ci95_cluster_bootstrap'][1]:+.3f}]); Wilcoxon p = {w['p_value']}")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    s = build(args.root, args.out)
    print(render_text(s))
    return 0


if __name__ == "__main__":
    sys.exit(main())
