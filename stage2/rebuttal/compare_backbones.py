#!/usr/bin/env python
"""Rebuttal table: backbone x format x seed on the SHARED first-N official rows, paired on identical episodes.

    python stage2/rebuttal/compare_backbones.py [--bundle circuit movie word] [--out stage2/rebuttal/results]

Reads per-episode JSON files directly (no model), so it works on partial runs (n is reported per cell):
  * the paper's Llama-3.1-8B seed-0 conditions are SLICED from the existing complete runs to the first N rows;
  * every other cell comes from outputs/.../eval_rebuttal_official<N>_<backbone>[_seed1]/<condition>/episodes/.
Per cell: mean metric with a 95% CI (Wilson for proportions, percentile bootstrap for means); per backbone/seed: paired
B - A and student - base differences with a paired episode bootstrap CI (10,000 resamples, seed 0) and the exact McNemar
p-value for binary metrics; plus the truncation / parse-failure rates that show whether a backbone's generation budget bound.
Writes <out>/compare_<bundle>.md and .json.  CPU only.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

import numpy as np

ROOT = "/path/to/REPO_ROOT/stage2"

# bundle -> how to read an episode and where the paper's seed-0 Llama conditions live
SPEC = {
    "circuit": {
        "bundle": f"{ROOT}/circuit/hpc_bundle", "rows": 100, "row_key": "official_row_idx", "select": lambda i: i % 3 == 0,   # stratified over the 3 inventories
        "metrics": {"success_at_18": ("binary", True), "bit_accuracy_at_18": ("mean", True)},
        "primary": "success_at_18",
        "parse_ok": lambda r: bool(r.get("final_parse_success")),
        "truncated": lambda r: bool(r.get("final_truncated")) or any(t.get("truncated") for t in r.get("turns", [])),
        "llama8_seed0": {"base": "outputs/stage2_circuit/eval_official300_4cond_seed0/base",
                         "A": "outputs/stage2_circuit/eval_official300_4cond_seed0/elbo_eig_student",
                         "B": "outputs/stage2_circuit/eval_official300_v2_3cond_seed0/elbo_eig_v2_student"},
        "cond": {"A": "elbo_eig_student", "B": "elbo_eig_v2_student"},
        "eval_dir": "outputs/stage2_circuit/eval_rebuttal_official{rows}_{bb}{seedtag}",
    },
    "movie": {
        "bundle": f"{ROOT}/movie/hpc_bundle_movie", "rows": 200, "row_key": "official_row_idx",
        "metrics": {"success_at_10": ("binary", True), "norm_rank": ("mean", False)},
        "primary": "success_at_10",
        "parse_ok": lambda r: bool(r.get("final_parse_success")),
        "truncated": lambda r: bool(r.get("final_truncated")) or any(t.get("truncated") for t in r.get("turns", [])),
        "llama8_seed0": {"base": "outputs/stage2_movie/eval_official1000_6cond_seed0/base",
                         "A": "outputs/stage2_movie/eval_official1000_6cond_seed0/elbo_eig_student",
                         "B": "outputs/stage2_movie/eval_official1000_v2_seed0/elbo_eig_student_v2"},
        "cond": {"A": "elbo_eig_student", "B": "elbo_eig_student_v2"},
        "eval_dir": "outputs/stage2_movie/eval_rebuttal_official{rows}_{bb}{seedtag}",
    },
    "word": {
        "bundle": f"{ROOT}/word/hpc_bundle_word", "rows": 100, "row_key": "row_idx",
        "metrics": {"attempts": ("mean", False), "success_at_3": ("binary", True), "solved": ("binary", True)},
        "primary": "attempts",
        "parse_ok": lambda r: int(r.get("n_invalid", 0)) == 0,
        "truncated": lambda r: any(t.get("truncated") for t in r.get("turns", []) if isinstance(t, dict)),
        "llama8_seed0": {"base": "outputs/stage2_word/eval_official400_7cond_seed0/base",
                         "A": "outputs/stage2_word/eval_official400_7cond_seed0/elbo_eig_action_only_student",
                         "B": "outputs/stage2_word/eval_official400_7cond_seed0/elbo_eig_student_v2"},
        "cond": {"A": "elbo_eig_action_only_student", "B": "elbo_eig_student_v2"},
        "eval_dir": "outputs/stage2_word/eval_rebuttal_official{rows}_{bb}{seedtag}",
    },
}
BACKBONES = [("llama31_8b", "Llama-3.1-8B", 0), ("llama31_8b", "Llama-3.1-8B", 1), ("qwen3_8b", "Qwen3-8B", 0), ("llama32_3b", "Llama-3.2-3B", 0)]
NB, SEED = 10000, 0


def load_cond(dirpath, rows, row_key, bundle, select=None):
    select = select or (lambda i: i < rows)
    out = {}
    for p in glob.glob(os.path.join(dirpath, "episodes", "row_*.json")):
        try:
            r = json.load(open(p))
        except Exception:
            continue
        i = int(r.get(row_key, -1))
        if 0 <= i and select(i):
            if bundle == "word":
                r["success_at_3"] = bool(r.get("solved")) and int(r.get("attempts", 99)) <= 3
            out[i] = r
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def boot_mean(x, rng):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (float("nan"), float("nan"))
    idx = rng.integers(0, len(x), size=(NB, len(x)))
    m = x[idx].mean(1)
    return (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    from math import comb
    k = min(b, c)
    p = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def cell(records, metric, kind):
    v = [float(r[metric]) for r in records.values() if metric in r]
    n = len(v)
    if n == 0:
        return {"n": 0}
    rng = np.random.default_rng(SEED)
    mean = float(np.mean(v))
    ci = wilson(int(round(sum(v))), n) if kind == "binary" else boot_mean(v, rng)
    return {"n": n, "mean": mean, "ci": ci}


def paired(a, b, metric, kind):
    """b minus a on shared rows."""
    rows = sorted(set(a) & set(b))
    if not rows:
        return {"n": 0}
    xa = np.array([float(a[i][metric]) for i in rows]); xb = np.array([float(b[i][metric]) for i in rows])
    d = xb - xa
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(d), size=(NB, len(d)))
    m = d[idx].mean(1)
    out = {"n": len(rows), "diff": float(d.mean()), "ci": (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))}
    if kind == "binary":
        out["discordant"] = (int(((xb == 1) & (xa == 0)).sum()), int(((xb == 0) & (xa == 1)).sum()))
        out["mcnemar_p"] = mcnemar_exact(*out["discordant"])
    return out


def fmt(c, pct=False):
    if not c or c.get("n", 0) == 0:
        return "–"
    s = 100 if pct else 1
    return f"{c['mean'] * s:.{1 if pct else 3}f} [{c['ci'][0] * s:.{1 if pct else 3}f}, {c['ci'][1] * s:.{1 if pct else 3}f}] (n={c['n']})"


def fmtd(d, pct=False):
    if not d or d.get("n", 0) == 0:
        return "–"
    s = 100 if pct else 1
    t = f"{d['diff'] * s:+.{1 if pct else 3}f} [{d['ci'][0] * s:+.{1 if pct else 3}f}, {d['ci'][1] * s:+.{1 if pct else 3}f}]"
    if "mcnemar_p" in d:
        t += f" p={d['mcnemar_p']:.2g} ({d['discordant'][0]}/{d['discordant'][1]})"
    return t + f" n={d['n']}"


def run_bundle(bk, outdir):
    S = SPEC[bk]
    rows, rk = S["rows"], S["row_key"]
    sel = S.get("select") or (lambda i: i < rows)
    table = {}
    for bb, disp, seed in BACKBONES:
        if bb == "llama31_8b" and seed == 0:
            conds = {k: load_cond(os.path.join(S["bundle"], v), rows, rk, bk, sel) for k, v in S["llama8_seed0"].items()}
            src = "sliced from the complete seed-0 runs"
        else:
            seedtag = "" if seed == 0 else f"_seed{seed}"
            d = os.path.join(S["bundle"], S["eval_dir"].format(rows=rows, bb=bb, seedtag=seedtag))
            suffix = "" if seed == 0 else f"_seed{seed}"
            conds = {"A": load_cond(os.path.join(d, S["cond"]["A"] + suffix), rows, rk, bk, sel),
                     "B": load_cond(os.path.join(d, S["cond"]["B"] + suffix), rows, rk, bk, sel)}
            if bb == "llama31_8b":
                conds["base"] = load_cond(os.path.join(S["bundle"], S["llama8_seed0"]["base"]), rows, rk, bk, sel)
            else:
                conds["base"] = load_cond(os.path.join(d, "base"), rows, rk, bk, sel)
            src = os.path.relpath(d, S["bundle"])
        entry = {"display": disp, "seed": seed, "source": src, "cells": {}, "paired": {}, "format_health": {}}
        for m, (kind, _) in S["metrics"].items():
            entry["cells"][m] = {k: cell(conds[k], m, kind) for k in ("base", "A", "B")}
            entry["paired"][m] = {"B-A": paired(conds["A"], conds["B"], m, kind), "A-base": paired(conds["base"], conds["A"], m, kind),
                                  "B-base": paired(conds["base"], conds["B"], m, kind)}
        for k in ("base", "A", "B"):
            rs = conds[k]
            if rs:
                entry["format_health"][k] = {"n": len(rs), "parse_ok_rate": float(np.mean([S["parse_ok"](r) for r in rs.values()])),
                                             "truncated_rate": float(np.mean([S["truncated"](r) for r in rs.values()]))}
        table[f"{bb}_seed{seed}"] = entry
    # seed spread on the paper's backbone
    spread = {}
    a0, a1 = table.get("llama31_8b_seed0"), table.get("llama31_8b_seed1")
    if a0 and a1:
        for m in S["metrics"]:
            for k in ("A", "B"):
                c0, c1 = a0["cells"][m][k], a1["cells"][m][k]
                if c0.get("n") and c1.get("n"):
                    spread[f"{m}:{k}"] = {"seed0": c0["mean"], "seed1": c1["mean"], "abs_diff": abs(c0["mean"] - c1["mean"])}
    # markdown
    pm = S["primary"]
    kind = S["metrics"][pm][0]
    pct = kind == "binary"
    L = [f"# {bk}: backbone x format x seed on {rows} shared official rows" + (" (stratified: row_idx % 3 == 0)" if bk == "circuit" else " (first rows of the frozen manifest)"), "",
         f"Primary metric: **{pm}** ({'higher' if S['metrics'][pm][1] else 'lower'} is better). Cells: mean [95% CI] (n). "
         "Paired columns: difference on identical episodes [paired bootstrap 95% CI], exact McNemar p and discordant counts for binary metrics.", ""]
    for m, (kd, _) in S["metrics"].items():
        p = kd == "binary"
        L += [f"## {m}", "", "| backbone | seed | base | A action-only | B belief scratchpad | B − A | A − base | B − base |", "|---|---|---|---|---|---|---|---|"]
        for key, e in table.items():
            c = e["cells"][m]; d = e["paired"][m]
            L.append(f"| {e['display']} | {e['seed']} | {fmt(c['base'], p)} | {fmt(c['A'], p)} | {fmt(c['B'], p)} | {fmtd(d['B-A'], p)} | {fmtd(d['A-base'], p)} | {fmtd(d['B-base'], p)} |")
        L.append("")
    L += ["## Format health (parse-ok rate / truncated-output rate)", "", "| backbone | seed | base | A | B |", "|---|---|---|---|---|"]
    for key, e in table.items():
        h = e["format_health"]
        f = lambda k: (f"{h[k]['parse_ok_rate']:.2f} / {h[k]['truncated_rate']:.2f} (n={h[k]['n']})" if k in h else "–")  # noqa: E731
        L.append(f"| {e['display']} | {e['seed']} | {f('base')} | {f('A')} | {f('B')} |")
    L += ["", "## Seed spread on Llama-3.1-8B (seed 0 vs seed 1, same rows)", ""]
    if spread:
        L += ["| metric:format | seed 0 | seed 1 | abs diff |", "|---|---|---|---|"]
        L += [f"| {k} | {v['seed0']:.3f} | {v['seed1']:.3f} | {v['abs_diff']:.3f} |" for k, v in spread.items()]
    else:
        L.append("(seed-1 results not available yet)")
    L += ["", "Sources: " + "; ".join(f"{e['display']} seed {e['seed']}: {e['source']}" for e in table.values()), ""]
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, f"compare_{bk}.md"), "w") as f:
        f.write("\n".join(L))
    with open(os.path.join(outdir, f"compare_{bk}.json"), "w") as f:
        json.dump({"bundle": bk, "rows": rows, "table": table, "seed_spread": spread}, f, indent=1, default=float)
    print("\n".join(L))
    return table


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", nargs="+", default=["circuit", "movie", "word"], choices=sorted(SPEC))
    ap.add_argument("--out", default=os.path.join(ROOT, "rebuttal", "results"))
    args = ap.parse_args(argv)
    for bk in args.bundle:
        run_bundle(bk, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
