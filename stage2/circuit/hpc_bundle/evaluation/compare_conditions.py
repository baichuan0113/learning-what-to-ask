"""CPU aggregation after both conditions finished (plan sections 15-18, 23):
verify both have all 300 row ids, build the paired comparison, exact McNemar,
paired bootstrap CIs, per-inventory tables; write paired_comparison.json,
overall_results.json and results_table.md.  Never overwrites a completed dir.

    python evaluation/compare_conditions.py --config <yaml>
"""

from __future__ import annotations

import argparse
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
from model_loader import CONDITIONS, resolve  # noqa: E402

DISPLAY = {"base": "Llama-3.1-8B-Instruct", "elbo_eig_student": "+ ELBO+EIG Distillation"}


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def fmt(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def headline_row(name, a):
    return (f"| {name} | {fmt(a['success_at_18'])} | {fmt(a['bit_accuracy_at_18'])} | "
            f"{fmt(a['final_parse_success_rate'])} | {fmt(a['valid_query_rate'])} | {fmt(a['repeated_query_rate'])} | "
            f"{fmt(a['eig_optimal_rate'])} | {fmt(a['mean_eig_regret'])} |")


def build(cfg_path: str, root: str, write: bool = True) -> dict:
    import yaml
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    recs = {}
    for c in CONDITIONS:
        traj = os.path.join(root, c, "trajectories.jsonl")
        if not os.path.exists(traj):
            raise RuntimeError(f"STOP: missing {traj}")
        recs[c] = read_jsonl(traj)
        ids = sorted(r["official_row_idx"] for r in recs[c])
        if ids != list(range(EXPECTED_ROWS)):
            raise RuntimeError(f"STOP: condition {c} has {len(ids)} rows / ids {ids[:3]}..{ids[-3:]}, "
                               f"expected exactly {EXPECTED_ROWS}")
    pairs = pair_records(recs["base"], recs["elbo_eig_student"])
    nb, ns = cfg["bootstrap"]["samples"], cfg["bootstrap"]["seed"]
    paired = {"n_pairs": len(pairs), "counts": paired_counts(pairs),
              "mcnemar_exact": None, "bootstrap": paired_bootstrap(pairs, nb, ns),
              "per_inventory": {}, "pairs": pairs}
    c = paired["counts"]
    paired["mcnemar_exact"] = mcnemar_exact(c["student_only_correct"], c["base_only_correct"])
    for inv in INVENTORIES:
        sub = [p for p in pairs if f"{p['inventory'][0]}/{p['inventory'][1]}/{p['inventory'][2]}" == inv]
        if sub:
            cc = paired_counts(sub)
            paired["per_inventory"][inv] = {"counts": cc,
                                            "mcnemar_exact": mcnemar_exact(cc["student_only_correct"], cc["base_only_correct"]),
                                            "success_diff": (cc["student_only_correct"] - cc["base_only_correct"]) / cc["n"]}
    overall = {"experiment_name": cfg["experiment_name"], "n_rows": EXPECTED_ROWS,
               "conditions": {c: {"display": DISPLAY[c], "overall": aggregate(recs[c]),
                                  "per_inventory": {inv: aggregate([r for r in recs[c]
                                                                    if f"{r['inventory'][0]}/{r['inventory'][1]}/{r['inventory'][2]}" == inv])
                                                    for inv in INVENTORIES}} for c in CONDITIONS},
               "paired": {k: v for k, v in paired.items() if k != "pairs"}}

    lines = ["# Official-300 results: Base vs ELBO+EIG student", "",
             "| Model | Success@18 ↑ | Bit Acc ↑ | Final Parse ↑ | Valid Query ↑ | Repeat ↓ | EIG Optimal ↑ | EIG Regret ↓ |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for cnd in CONDITIONS:
        lines.append(headline_row(DISPLAY[cnd], overall["conditions"][cnd]["overall"]))
    lines += ["", "## Per inventory (AND/OR/NOT)", "",
              "| Model | Inventory | N | Success@18 | Bit Acc | Final Parse | Valid Query | Repeat | EIG Optimal | EIG Regret |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for cnd in CONDITIONS:
        for inv in INVENTORIES + ["overall"]:
            a = overall["conditions"][cnd]["overall"] if inv == "overall" else overall["conditions"][cnd]["per_inventory"][inv]
            lines.append(f"| {DISPLAY[cnd]} | {inv} | {a['n_episodes']} | {fmt(a['success_at_18'])} | {fmt(a['bit_accuracy_at_18'])} | "
                         f"{fmt(a['final_parse_success_rate'])} | {fmt(a['valid_query_rate'])} | {fmt(a['repeated_query_rate'])} | "
                         f"{fmt(a['eig_optimal_rate'])} | {fmt(a['mean_eig_regret'])} |")
    b = paired["bootstrap"]
    mc = paired["mcnemar_exact"]
    lines += ["", "## Paired comparison (same 300 official rows)", "",
              f"- both_correct = {c['both_correct']}, student_only_correct = {c['student_only_correct']}, "
              f"base_only_correct = {c['base_only_correct']}, both_wrong = {c['both_wrong']}",
              f"- exact McNemar: n_student_only = {mc['n_student_only']}, n_base_only = {mc['n_base_only']}, "
              f"p-value = {mc['p_value']:.4g}",
              f"- paired Success@18 difference (student - base) = {b['success_diff_student_minus_base']['mean']:.3f} "
              f"[95% CI {b['success_diff_student_minus_base']['ci_low']:.3f}, {b['success_diff_student_minus_base']['ci_high']:.3f}]",
              f"- Base Success@18 = {b['base_success']['mean']:.3f} [{b['base_success']['ci_low']:.3f}, {b['base_success']['ci_high']:.3f}]; "
              f"Student Success@18 = {b['student_success']['mean']:.3f} [{b['student_success']['ci_low']:.3f}, {b['student_success']['ci_high']:.3f}]",
              f"- Base Bit Acc = {b['base_bit_accuracy']['mean']:.3f} [{b['base_bit_accuracy']['ci_low']:.3f}, {b['base_bit_accuracy']['ci_high']:.3f}]; "
              f"Student Bit Acc = {b['student_bit_accuracy']['mean']:.3f} [{b['student_bit_accuracy']['ci_low']:.3f}, {b['student_bit_accuracy']['ci_high']:.3f}]",
              f"- bootstrap: {nb} resamples, seed {ns}, percentile 95% CI", ""]
    table = "\n".join(lines) + "\n"
    if write:
        with open(os.path.join(root, "paired_comparison.json"), "w") as f:
            json.dump(paired, f, indent=1)
        with open(os.path.join(root, "overall_results.json"), "w") as f:
            json.dump(overall, f, indent=1)
        with open(os.path.join(root, "results_table.md"), "w") as f:
            f.write(table)
    return {"overall": overall, "paired": paired, "table": table}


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
