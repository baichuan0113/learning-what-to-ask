"""CPU aggregation for an N-condition official-300 evaluation (plan sections 28-30):
verify every condition has all 300 row ids, build every pairwise comparison
(each student vs base AND student vs student) with exact McNemar + paired
bootstrap CIs, per-inventory tables; write paired_comparison.json,
overall_results.json and results_table.md.  Never overwrites a completed dir.
No expected ordering is encoded anywhere.

    python evaluation/compare_multi_conditions.py --config <yaml>
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)

from interactive_environment import EXPECTED_ROWS  # noqa: E402
from metrics import (INVENTORIES, aggregate, mcnemar_exact, pair_records, paired_bootstrap,  # noqa: E402
                     paired_counts)
from model_loader import conditions_of, resolve, student_info  # noqa: E402


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def fmt(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def display_of(cfg, c):
    if c == "base":
        return cfg.get("base_display", "Base Llama-3.1-8B-Instruct")
    return student_info(cfg, c)["display"]


def teacher_source(cfg, c):
    return "none" if c == "base" else student_info(cfg, c)["teacher_source"]


def inv_label(r):
    return f"{r['inventory'][0]}/{r['inventory'][1]}/{r['inventory'][2]}"


def compare_pair(a_recs, b_recs, nb, ns):
    """a = reference ('base' slot), b = compared ('student' slot) in metrics.pair_records terms."""
    pairs = pair_records(a_recs, b_recs)
    c = paired_counts(pairs)
    out = {"n_pairs": len(pairs), "counts": {"both_correct": c["both_correct"], "b_only_correct": c["student_only_correct"],
                                             "a_only_correct": c["base_only_correct"], "both_wrong": c["both_wrong"], "n": c["n"]},
           "mcnemar_exact": mcnemar_exact(c["student_only_correct"], c["base_only_correct"]),
           "bootstrap": paired_bootstrap(pairs, nb, ns), "per_inventory": {}}
    for inv in INVENTORIES:
        sub = [p for p in pairs if f"{p['inventory'][0]}/{p['inventory'][1]}/{p['inventory'][2]}" == inv]
        if sub:
            cc = paired_counts(sub)
            out["per_inventory"][inv] = {"counts": cc, "mcnemar_exact": mcnemar_exact(cc["student_only_correct"], cc["base_only_correct"]),
                                         "success_diff_b_minus_a": (cc["student_only_correct"] - cc["base_only_correct"]) / cc["n"]}
    return out


def build(cfg_path: str, root: str, write: bool = True) -> dict:
    import yaml
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    conds = conditions_of(cfg)
    recs = {}
    for c in conds:
        traj = os.path.join(root, c, "trajectories.jsonl")
        if not os.path.exists(traj):
            raise RuntimeError(f"STOP: missing {traj}")
        recs[c] = read_jsonl(traj)
        ids = sorted(r["official_row_idx"] for r in recs[c])
        if ids != list(range(EXPECTED_ROWS)):
            raise RuntimeError(f"STOP: condition {c} has {len(ids)} rows, expected exactly {EXPECTED_ROWS}")
    thetas = {c: [r["theta_star"] for r in sorted(recs[c], key=lambda r: r["official_row_idx"])] for c in conds}
    if any(thetas[c] != thetas["base"] for c in conds):
        raise RuntimeError("STOP: official rows differ across conditions")
    nb, ns = cfg["bootstrap"]["samples"], cfg["bootstrap"]["seed"]
    comparisons = {}
    for a, b in itertools.combinations(conds, 2):
        comparisons[f"{b}_vs_{a}"] = {"a": a, "b": b, **compare_pair(recs[a], recs[b], nb, ns)}
    overall = {"experiment_name": cfg["experiment_name"], "n_rows": EXPECTED_ROWS, "conditions_order": conds,
               "conditions": {c: {"display": display_of(cfg, c), "teacher_source": teacher_source(cfg, c),
                                  "overall": aggregate(recs[c]),
                                  "per_inventory": {inv: aggregate([r for r in recs[c] if inv_label(r) == inv]) for inv in INVENTORIES}}
                              for c in conds},
               "comparisons": {k: {kk: vv for kk, vv in v.items()} for k, v in comparisons.items()}}

    L = [f"# Official-300 results: {cfg['experiment_name']}", "",
         "| Student condition | Teacher source | Success@18 | Bit Acc | Final Parse | Valid Query | Repeat | EIG Optimal | EIG Regret |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for c in conds:
        a = overall["conditions"][c]["overall"]
        L.append(f"| {display_of(cfg, c)} | {teacher_source(cfg, c)} | {fmt(a['success_at_18'])} | {fmt(a['bit_accuracy_at_18'])} | "
                 f"{fmt(a['final_parse_success_rate'])} | {fmt(a['valid_query_rate'])} | {fmt(a['repeated_query_rate'])} | "
                 f"{fmt(a['eig_optimal_rate'])} | {fmt(a['mean_eig_regret'])} |")
    L += ["", "## Per inventory (AND/OR/NOT)", "",
          "| Model | Inventory | N | Success@18 | Bit Acc | Final Parse | Valid Query | Repeat | EIG Optimal | EIG Regret |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in conds:
        for inv in INVENTORIES + ["overall"]:
            a = overall["conditions"][c]["overall"] if inv == "overall" else overall["conditions"][c]["per_inventory"][inv]
            L.append(f"| {display_of(cfg, c)} | {inv} | {a['n_episodes']} | {fmt(a['success_at_18'])} | {fmt(a['bit_accuracy_at_18'])} | "
                     f"{fmt(a['final_parse_success_rate'])} | {fmt(a['valid_query_rate'])} | {fmt(a['repeated_query_rate'])} | "
                     f"{fmt(a['eig_optimal_rate'])} | {fmt(a['mean_eig_regret'])} |")
    L += ["", "## Paired comparisons (same 300 official rows)", "",
          "| B vs A | both correct | B only | A only | both wrong | McNemar p | Success diff (B − A) [95% CI] | Bit Acc diff (B − A) [95% CI] |",
          "|---|---:|---:|---:|---:|---:|---|---|"]
    for k, v in comparisons.items():
        c, bs = v["counts"], v["bootstrap"]
        d, e = bs["success_diff_student_minus_base"], bs["bit_accuracy_diff_student_minus_base"]
        L.append(f"| {display_of(cfg, v['b'])} vs {display_of(cfg, v['a'])} | {c['both_correct']} | {c['b_only_correct']} | {c['a_only_correct']} | "
                 f"{c['both_wrong']} | {v['mcnemar_exact']['p_value']:.3g} | {d['mean']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] | "
                 f"{e['mean']:+.3f} [{e['ci_low']:+.3f}, {e['ci_high']:+.3f}] |")
    L += ["", f"Bootstrap: {nb} resamples, seed {ns}, percentile 95% CI; McNemar: exact two-sided binomial on discordant pairs.", ""]
    table = "\n".join(lines for lines in L) + "\n"
    if write:
        with open(os.path.join(root, "paired_comparison.json"), "w") as f:
            json.dump(comparisons, f, indent=1)
        with open(os.path.join(root, "overall_results.json"), "w") as f:
            json.dump(overall, f, indent=1)
        with open(os.path.join(root, "results_table.md"), "w") as f:
            f.write(table)
    return {"overall": overall, "comparisons": comparisons, "table": table}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    import yaml
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    root = resolve(cfg["output_dir"])
    if os.path.exists(os.path.join(root, "overall_results.json")):
        raise RuntimeError(f"STOP: {root}/overall_results.json exists; completed evaluation dirs are immutable")
    res = build(args.config, root, write=True)
    print(res["table"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
