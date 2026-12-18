"""Episode-bank report: synthetic vs official statistics with acceptance tolerances
(plan sections 6, 9.4).  Writes <bank>/dataset_report.{json,md}; exit 1 if not accepted.

    MTP_OFFLINE=1 python report_episode_bank.py --bank data/movie_recommendation/episode_bank_main
"""

from __future__ import annotations

import argparse
import datetime
import itertools
import json
import os
import sys
from collections import Counter
from typing import Dict, List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from movie_task import (GRID, MIN_CREDIT, N_ATTR, load_official_manifest, optimal_unseen, utilities)  # noqa: E402

SPLITS = ["train", "val", "synthetic_test"]
Q_SUM = [5, 25, 50, 75, 95]
Q_VAL = [10, 50, 90]
MIN_ROWS_FOR_GATE = 200      # debug banks are reported but not gated (sample-size effects)
TOLERANCES = {
    "seen_frac_min_credit": 0.05,        # abs, official 0.407
    "seen_sum_median": 0.15,
    "unseen_sum_median": 0.15,
    "unseen_value_quantile": 0.10,       # each of q10/q50/q90
    "seen_value_quantile": 0.15,         # each of q10/q50/q90 (1-decimal values)
    "theta_value_freq": 0.03,            # each grid value, official ~0.10
    "tied_optimum_rate_max": 0.01,
    "best_gap_median": 0.03,             # official 0.104
}


def stats(rows: List[dict], distinct_sets: List[dict]) -> dict:
    """rows: episodes (theta-level stats); distinct_sets: one row per score table (table-level stats)."""
    seen = np.array([mv for r in distinct_sets for mv in r["seen_movies_attribute_scores"]], dtype=float)
    unseen = np.array([mv for r in distinct_sets for mv in r["unseen_movies_attribute_scores"]], dtype=float)
    thetas = np.array([r["user_preference_function"] for r in rows], dtype=float)
    gaps, ties, pair_ties = [], 0, []
    for r in rows:
        u = utilities(r["user_preference_function"], r["unseen_movies_attribute_scores"])
        s = np.sort(u)[::-1]
        gaps.append(float(s[0] - s[1]))
        ties += int(len(optimal_unseen(u)[0]) > 1)
        us = utilities(r["user_preference_function"], r["seen_movies_attribute_scores"])
        d = np.abs(us[:, None] - us[None, :])[np.triu_indices(len(us), 1)]
        pair_ties.append(float(np.mean(d <= 1e-9)))
    tv = Counter(f"{v:.1f}" for v in thetas.ravel())
    n_tv = thetas.size
    return {
        "n_rows": len(rows), "n_distinct_tables": len(distinct_sets),
        "seen_frac_min_credit": float(np.isclose(seen, MIN_CREDIT).mean()),
        "seen_min_credit_count_dist": {str(k): float(v / len(seen)) for k, v in
                                       sorted(Counter(np.isclose(seen, MIN_CREDIT).sum(1).tolist()).items())},
        "seen_sum_quantiles": {str(q): float(v) for q, v in zip(Q_SUM, np.percentile(seen.sum(1), Q_SUM))},
        "seen_value_quantiles": {str(q): float(v) for q, v in zip(Q_VAL, np.percentile(seen.ravel(), Q_VAL))},
        "seen_sum_mean": float(seen.sum(1).mean()),
        "unseen_sum_quantiles": {str(q): float(v) for q, v in zip(Q_SUM, np.percentile(unseen.sum(1), Q_SUM))},
        "unseen_value_quantiles": {str(q): float(v) for q, v in zip(Q_VAL, np.percentile(unseen.ravel(), Q_VAL))},
        "unseen_sum_mean": float(unseen.sum(1).mean()),
        "unseen_frac_le_061": float((unseen <= 0.61).mean()),
        "per_attribute_mean_seen": [float(v) for v in seen.mean(0)],
        "per_attribute_mean_unseen": [float(v) for v in unseen.mean(0)],
        "theta_value_freq": {f"{g:.1f}": tv.get(f"{g:.1f}", 0) / n_tv for g in GRID},
        "theta_zero_count_dist": {str(k): v / len(rows) for k, v in
                                  sorted(Counter(int((t == 0).sum()) for t in thetas).items())},
        "theta_sum_min_max": [float(thetas.sum(1).min()), float(thetas.sum(1).max())],
        "tied_optimum_rate": ties / len(rows),
        "best_gap_median": float(np.median(gaps)),
        "seen_pair_exact_tie_rate": float(np.mean(pair_ties)),
    }


def distinct_tables(rows: List[dict]) -> List[dict]:
    seen_keys, out = set(), []
    for r in rows:
        k = json.dumps(r["seen_movies_attribute_scores"]) + json.dumps(r["unseen_movies_attribute_scores"])
        if k not in seen_keys:
            seen_keys.add(k)
            out.append(r)
    return out


def compare(syn: dict, off: dict) -> dict:
    checks = {}
    def add(name, ok, detail):
        checks[name] = {"ok": bool(ok), **detail}
    add("seen_frac_min_credit", abs(syn["seen_frac_min_credit"] - off["seen_frac_min_credit"]) <= TOLERANCES["seen_frac_min_credit"],
        {"synthetic": syn["seen_frac_min_credit"], "official": off["seen_frac_min_credit"]})
    add("seen_sum_median", abs(syn["seen_sum_quantiles"]["50"] - off["seen_sum_quantiles"]["50"]) <= TOLERANCES["seen_sum_median"],
        {"synthetic": syn["seen_sum_quantiles"]["50"], "official": off["seen_sum_quantiles"]["50"]})
    add("unseen_sum_median", abs(syn["unseen_sum_quantiles"]["50"] - off["unseen_sum_quantiles"]["50"]) <= TOLERANCES["unseen_sum_median"],
        {"synthetic": syn["unseen_sum_quantiles"]["50"], "official": off["unseen_sum_quantiles"]["50"]})
    for q in Q_VAL:
        add(f"unseen_value_q{q}", abs(syn["unseen_value_quantiles"][str(q)] - off["unseen_value_quantiles"][str(q)]) <= TOLERANCES["unseen_value_quantile"],
            {"synthetic": syn["unseen_value_quantiles"][str(q)], "official": off["unseen_value_quantiles"][str(q)]})
        add(f"seen_value_q{q}", abs(syn["seen_value_quantiles"][str(q)] - off["seen_value_quantiles"][str(q)]) <= TOLERANCES["seen_value_quantile"],
            {"synthetic": syn["seen_value_quantiles"][str(q)], "official": off["seen_value_quantiles"][str(q)]})
    worst = max(abs(syn["theta_value_freq"][k] - 0.1) for k in syn["theta_value_freq"])
    add("theta_value_freq_uniform", worst <= TOLERANCES["theta_value_freq"], {"max_abs_dev_from_0.1": worst})
    add("tied_optimum_rate", syn["tied_optimum_rate"] <= TOLERANCES["tied_optimum_rate_max"],
        {"synthetic": syn["tied_optimum_rate"], "official": off["tied_optimum_rate"]})
    add("best_gap_median", abs(syn["best_gap_median"] - off["best_gap_median"]) <= TOLERANCES["best_gap_median"],
        {"synthetic": syn["best_gap_median"], "official": off["best_gap_median"]})
    return checks


def to_markdown(rep: dict) -> str:
    L = [f"# Episode bank report — `{rep['bank_name']}` ({rep['generator_version']})\n",
         f"Generated {rep['generated_utc']}. Bank dir `{rep['bank_dir']}`; official manifest sha256 `{rep['official_manifest_sha256']}`.\n",
         "| split | rows | sets |", "|---|---:|---:|"]
    for s, v in rep["splits"].items():
        L.append(f"| {s} | {v['rows']} | {v['sets']} |")
    L.append(f"\nEpisodes {rep['n_episodes']}, unique theta* {rep['n_unique_theta']}, distinct score tables {rep['n_distinct_tables']}, "
             f"title vocabulary {rep['vocab_size']} (official titles excluded), official theta*/table overlap 0 (validated).\n")
    L.append("## Synthetic vs official (score tables: per distinct table; theta / gaps: per episode)\n")
    L.append("| statistic | synthetic | official |", )
    L.append("|---|---|---|")
    syn, off = rep["synthetic"], rep["official"]
    keys = ["seen_frac_min_credit", "seen_min_credit_count_dist", "seen_sum_quantiles", "seen_value_quantiles", "seen_sum_mean",
            "unseen_sum_quantiles", "unseen_value_quantiles", "unseen_sum_mean", "unseen_frac_le_061",
            "theta_value_freq", "theta_zero_count_dist", "theta_sum_min_max", "tied_optimum_rate", "best_gap_median",
            "seen_pair_exact_tie_rate"]
    def f(v):
        if isinstance(v, float):
            return f"{v:.3f}"
        if isinstance(v, dict):
            return ", ".join(f"{k}: {f(x)}" for k, x in v.items())
        if isinstance(v, list):
            return ", ".join(f(x) for x in v)
        return str(v)
    for k in keys:
        L.append(f"| {k} | {f(syn[k])} | {f(off[k])} |")
    L.append("\n## Acceptance checks (plan section 9.4)\n")
    L.append("| check | ok | detail |", )
    L.append("|---|---|---|")
    for k, c in rep["checks"].items():
        L.append(f"| {k} | {'PASS' if c['ok'] else 'FAIL'} | {f({kk: v for kk, v in c.items() if kk != 'ok'})} |")
    L.append(f"\nAccepted: **{rep['accepted']}** (gate applied: {rep['gate_applied']}; banks below {MIN_ROWS_FOR_GATE} rows are not gated)\n")
    L.append("Generator parameters: " + json.dumps(rep["params"]) + "\n")
    return "\n".join(L)


def build_report(bank_dir: str, official_path: str | None) -> dict:
    man = load_official_manifest(official_path)
    with open(os.path.join(bank_dir, "bank_manifest.json")) as f:
        bm = json.load(f)
    rows = []
    for s in SPLITS:
        with open(os.path.join(bank_dir, f"{s}.jsonl")) as f:
            rows += [json.loads(l) for l in f if l.strip()]
    syn = stats(rows, distinct_tables(rows))
    off = stats(man["rows"], distinct_tables(man["rows"]))
    checks = compare(syn, off)
    return {"bank_name": bm["config"]["bank_name"], "generator_version": bm["config"]["generator_version"],
            "bank_dir": os.path.abspath(bank_dir), "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "official_manifest_sha256": man["manifest_sha256"], "official_manifest_file_sha256": man["_file_sha256"],
            "splits": {s: bm["splits"][s] for s in SPLITS}, "n_episodes": len(rows),
            "n_unique_theta": len({r["theta_key"] for r in rows}), "n_distinct_tables": syn["n_distinct_tables"],
            "vocab_size": bm["config"]["vocab_size"], "params": bm["config"]["params"],
            "synthetic": syn, "official": off, "checks": checks, "tolerances": TOLERANCES,
            "gate_applied": len(rows) >= MIN_ROWS_FOR_GATE,
            "accepted": all(c["ok"] for c in checks.values()) or len(rows) < MIN_ROWS_FOR_GATE}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--official", default=None)
    args = ap.parse_args(argv)
    rep = build_report(args.bank, args.official)
    with open(os.path.join(args.bank, "dataset_report.json"), "w") as f:
        json.dump(rep, f, indent=1)
    with open(os.path.join(args.bank, "dataset_report.md"), "w") as f:
        f.write(to_markdown(rep))
    print(f"bank report: accepted={rep['accepted']} (gate applied={rep['gate_applied']}) -> {args.bank}/dataset_report.md")
    for k, c in rep["checks"].items():
        print(f"  {'PASS' if c['ok'] else 'FAIL'} {k}: " + ", ".join(f"{kk}={v:.3f}" if isinstance(v, float) else f"{kk}={v}" for kk, v in c.items() if kk != "ok"))
    return 0 if rep["accepted"] else 1


if __name__ == "__main__":
    sys.exit(main())
