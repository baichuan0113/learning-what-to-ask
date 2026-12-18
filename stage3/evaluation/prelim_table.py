"""Preliminary / cross-run Level-1 + headline table on the first N official rows, paired by row against a base condition
(stage3 plan rev 2, sections 9-11; also the P0 single-source matrix).  Reads per-episode files directly, so partial runs
(e.g. a --limit 100 evaluation) can be tabulated; conditions whose rows are missing are reported as such, never invented.

    python stage3/evaluation/prelim_table.py --task circuit --rows 100 --base <dir>:<cond> --cond <dir>:<cond> [--cond ...] \
        [--label <cond>=<display> ...] --out <md> [--json <json>]

Statistics vs the base (same rows): paired bootstrap 95 % CI of the mean difference (10,000 resamples, seed 0) for every metric,
exact McNemar on the discordant pairs for binary metrics (success, identified/isolated), Wilcoxon (non-zero differences) for regret."""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from oracle_metrics import HIGHER, LOWER, per_episode  # noqa: E402

ROW_KEY = {"circuit": "official_row_idx", "movie": "official_row_idx", "word": "row_idx"}
BINARY = {"circuit": ("success_at_18", "identified_at_18"), "movie": ("success_at_10", "identified_at_10"), "word": ("success_at_3", "isolated_by_2", "isolated_by_3")}
HEADLINE = {"circuit": ("success_at_18", "bit_accuracy", "eig_regret", "eig_optimal_rate", "identified_at_18", "valid_rate", "repeat_rate", "foreign_rate"),
            "movie": ("success_at_10", "norm_rank", "ref_eig_regret", "ref_eig_optimal_rate", "ref_p_best_at_10", "valid_rate", "repeat_rate", "foreign_rate"),
            "word": ("mean_attempts", "success_at_3", "exact_eig_regret", "exact_eig_optimal", "isolated_by_3", "attempt_in_exact_set", "valid_rate", "repeat_rate", "foreign_rate")}


def load_rows(task, spec, n):
    d, cond = spec.split(":", 1)
    out = {}
    for f in glob.glob(os.path.join(d, cond, "episodes", "row_*.json")):
        try:
            r = json.load(open(f))
        except Exception:  # noqa: BLE001
            continue
        idx = int(r[ROW_KEY[task]])
        if idx < n and r.get("model_condition") == cond:
            out[idx] = per_episode(task, r)
    return out


def mcnemar_exact(b_only, a_only):
    from scipy.stats import binomtest
    n = b_only + a_only
    return 1.0 if n == 0 else float(binomtest(b_only, n, 0.5).pvalue)


def paired_bootstrap(diffs, n=10000, seed=0):
    rng = np.random.RandomState(seed)
    d = np.asarray(diffs, dtype=float)
    idx = rng.randint(0, len(d), size=(n, len(d)))
    m = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def wilcoxon_p(diffs):
    from scipy.stats import wilcoxon
    d = [x for x in diffs if x != 0]
    return None if len(d) < 5 else float(wilcoxon(d).pvalue)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["circuit", "movie", "word"])
    ap.add_argument("--rows", type=int, required=True)
    ap.add_argument("--base", required=True, help="<dir>:<condition>")
    ap.add_argument("--cond", action="append", default=[], help="<dir>:<condition> (repeatable)")
    ap.add_argument("--label", action="append", default=[], help="<condition>=<display>")
    ap.add_argument("--title", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    labels = dict(l.split("=", 1) for l in args.label)          # keyed by condition name, or by "<dir>:<condition>" when two runs share a name
    task, N = args.task, args.rows
    specs = [args.base] + args.cond
    data = {sp: load_rows(task, sp, N) for sp in specs}
    keys = HEADLINE[task]
    L = [f"# {args.title or f'Preliminary {task} results, official rows 0-{N - 1}'}", "",
         f"Rows 0–{N - 1}; per-episode means; paired statistics vs the base on the rows both conditions have.", "",
         "| Condition | rows | " + " | ".join(keys) + " |", "|---|---:|" + "---:|" * len(keys)]
    summary = {}
    for sp in specs:
        rows = data[sp]
        name = labels.get(sp, labels.get(sp.split(":", 1)[1], sp.split(":", 1)[1]))
        if not rows:
            L.append(f"| {name} | 0 / {N} | " + " | ".join("missing" for _ in keys) + " |")
            continue
        s = {k: (None if all(r.get(k) is None for r in rows.values()) else float(np.mean([r[k] for r in rows.values() if r.get(k) is not None]))) for k in keys}
        summary[sp] = {"n": len(rows), **s}
        L.append(f"| {name} | {len(rows)} / {N} | " + " | ".join("n/a" if s[k] is None else f"{s[k]:.3f}" for k in keys) + " |")
    base_rows = data[args.base]
    L += ["", "## Paired vs the base (same rows)", "", "| Condition | paired rows | metric | diff (cond − base) [95 % CI] | test |", "|---|---:|---|---|---|"]
    stats = {}
    for sp in args.cond:
        rows = data[sp]
        common = sorted(set(rows) & set(base_rows))
        name = labels.get(sp, labels.get(sp.split(":", 1)[1], sp.split(":", 1)[1]))
        if len(common) < 5:
            L.append(f"| {name} | {len(common)} | – | not enough paired rows | – |")
            continue
        stats[sp] = {"paired_rows": len(common)}
        for k in keys:
            if k == "foreign_rate" or any(rows[i].get(k) is None or base_rows[i].get(k) is None for i in common):
                continue
            diffs = [rows[i][k] - base_rows[i][k] for i in common]
            m, lo, hi = paired_bootstrap(diffs)
            if k in BINARY[task]:
                b_only = sum(1 for i in common if rows[i][k] > base_rows[i][k])
                a_only = sum(1 for i in common if rows[i][k] < base_rows[i][k])
                test = f"McNemar exact p = {mcnemar_exact(b_only, a_only):.2e} ({b_only} cond only / {a_only} base only)"
            else:
                p = wilcoxon_p(diffs)
                test = "Wilcoxon p = " + ("n/a" if p is None else f"{p:.2e}")
            stats[sp][k] = {"diff": m, "ci": [lo, hi], "test": test}
            L.append(f"| {name} | {len(common)} | {k} | {m:+.3f} [{lo:+.3f}, {hi:+.3f}] | {test} |")
    text = "\n".join(L) + "\n"
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    open(args.out, "w").write(text)
    if args.json:
        json.dump({"task": task, "rows": N, "summary": summary, "paired": stats}, open(args.json, "w"), indent=1)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
