"""CPU aggregation for an N-condition v2 evaluation: every condition must have all rows (official 300 or the synthetic
subset) in ONE output dir; builds every pairwise comparison (exact McNemar + paired bootstrap), per-inventory tables,
belief diagnostics; writes paired_comparison.json, overall_results.json, results_table.md.  Never overwrites a completed dir.

    python evaluation/official_v2/compare_multi_conditions.py --config <yaml>
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from metrics_v2 import INVENTORIES, aggregate, mcnemar_exact, pair_records, paired_bootstrap, paired_counts  # noqa: E402
from loader_v2 import conditions_of, display_of, protocol_of, resolve, student_info  # noqa: E402


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def fmt(x, nd=3):
    return "n/a" if x is None or x != x else f"{x:.{nd}f}"


def teacher_source(cfg, c):
    return "none" if c == "base" else student_info(cfg, c)["teacher_source"]


def inv_label(r):
    return f"{r['inventory'][0]}/{r['inventory'][1]}/{r['inventory'][2]}"


def compare_pair(a_recs, b_recs, nb, ns):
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
    N = int(cfg["expected_rows"])
    recs = {}
    for c in conds:
        traj = os.path.join(root, c, "trajectories.jsonl")
        if not os.path.exists(traj):
            raise RuntimeError(f"STOP: missing {traj}")
        recs[c] = read_jsonl(traj)
        ids = sorted(r["official_row_idx"] for r in recs[c])
        # 2026-11-10 (rebuttal): rows.stride = s selects official rows 0, s, 2s, ... (stratified subset), so the expected ids are
        # s*k, k < N -- not 0..N-1 (the old check rejected a complete stride-3 run with "has 100 rows, expected exactly 100")
        stride = int((cfg.get("rows") or {}).get("stride", 1) or 1)
        expected = [stride * k for k in range(N)]
        if ids != expected:
            raise RuntimeError(f"STOP: condition {c} has {len(ids)} rows with ids {ids[:3]}..{ids[-1:]}, expected {N} rows with ids "
                               f"{expected[:3]}..{expected[-1:]} (rows.stride={stride})")
    thetas = {c: [r["theta_star"] for r in sorted(recs[c], key=lambda r: r["official_row_idx"])] for c in conds}
    if any(thetas[c] != thetas[conds[0]] for c in conds):
        raise RuntimeError("STOP: rows differ across conditions")
    nb, ns = cfg["bootstrap"]["samples"], cfg["bootstrap"]["seed"]
    comparisons = {}
    for a, b in itertools.combinations(conds, 2):
        comparisons[f"{b}_vs_{a}"] = {"a": a, "b": b, **compare_pair(recs[a], recs[b], nb, ns)}
    key = {}
    for item in cfg.get("key_contrasts") or []:
        b, a, label = item
        k = f"{b}_vs_{a}"
        if k not in comparisons:                     # reversed order requested
            comparisons[k] = {"a": a, "b": b, **compare_pair(recs[a], recs[b], nb, ns)}
        key[k] = {"label": label, **comparisons[k]}
    overall = {"experiment_name": cfg["experiment_name"], "n_rows": N, "rows": cfg.get("rows", {"source": "official"}),
               "conditions_order": conds,
               "conditions": {c: {"display": display_of(cfg, c), "teacher_source": teacher_source(cfg, c), "protocol": protocol_of(cfg, c),
                                  "overall": aggregate(recs[c]),
                                  "per_inventory": {inv: aggregate([r for r in recs[c] if inv_label(r) == inv]) for inv in INVENTORIES}}
                              for c in conds},
               "comparisons": comparisons, "key_contrasts": key}
    src = overall["rows"]["source"]
    L = [f"# Results ({src}, N = {N}): {cfg['experiment_name']}", "",
         "| Condition | Teacher source | Protocol | Success@18 | Bit Acc | Final Parse | Valid Query | Repeat | EIG Optimal | EIG Regret | identified@18 | belief ok (Q) | final belief ok | belief MAE (final) | guess = belief |",
         "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in conds:
        a = overall["conditions"][c]["overall"]
        L.append(f"| {display_of(cfg, c)} | {teacher_source(cfg, c)} | {protocol_of(cfg, c)} | {fmt(a['success_at_18'])} | {fmt(a['bit_accuracy_at_18'])} | "
                 f"{fmt(a['final_parse_success_rate'])} | {fmt(a['valid_query_rate'])} | {fmt(a['repeated_query_rate'])} | "
                 f"{fmt(a['eig_optimal_rate'])} | {fmt(a['mean_eig_regret'])} | {fmt(a.get('identified_at_18_rate'))} | "
                 f"{fmt(a.get('belief_ok_rate_queries'))} | {fmt(a.get('final_belief_ok_rate'))} | {fmt(a.get('mean_final_belief_mae'))} | "
                 f"{fmt(a.get('guess_consistent_with_belief_rate'))} |")
    L += ["", "## Per inventory (AND/OR/NOT)", "", "| Condition | Inventory | N | Success@18 | Bit Acc | Final Parse | EIG Optimal | EIG Regret |",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
    for c in conds:
        for inv in INVENTORIES + ["overall"]:
            a = overall["conditions"][c]["overall"] if inv == "overall" else overall["conditions"][c]["per_inventory"][inv]
            L.append(f"| {display_of(cfg, c)} | {inv} | {a['n_episodes']} | {fmt(a['success_at_18'])} | {fmt(a['bit_accuracy_at_18'])} | "
                     f"{fmt(a['final_parse_success_rate'])} | {fmt(a['eig_optimal_rate'])} | {fmt(a['mean_eig_regret'])} |")
    if key:
        L += ["", "## Key contrasts (paired on identical rows)", "",
              "| Contrast | B vs A | B only | A only | both | neither | McNemar p | Success diff (B − A) [95% CI] |", "|---|---|---:|---:|---:|---:|---:|---|"]
        for k, v in key.items():
            c, d = v["counts"], v["bootstrap"]["success_diff_student_minus_base"]
            L.append(f"| {v['label']} | {display_of(cfg, v['b'])} vs {display_of(cfg, v['a'])} | {c['b_only_correct']} | {c['a_only_correct']} | "
                     f"{c['both_correct']} | {c['both_wrong']} | {v['mcnemar_exact']['p_value']:.3g} | {d['mean']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] |")
    L += ["", "## All paired comparisons", "",
          "| B vs A | both correct | B only | A only | both wrong | McNemar p | Success diff (B − A) [95% CI] | Bit Acc diff (B − A) [95% CI] |",
          "|---|---:|---:|---:|---:|---:|---|---|"]
    for k, v in comparisons.items():
        c, bs = v["counts"], v["bootstrap"]
        d, e = bs["success_diff_student_minus_base"], bs["bit_accuracy_diff_student_minus_base"]
        L.append(f"| {display_of(cfg, v['b'])} vs {display_of(cfg, v['a'])} | {c['both_correct']} | {c['b_only_correct']} | {c['a_only_correct']} | "
                 f"{c['both_wrong']} | {v['mcnemar_exact']['p_value']:.3g} | {d['mean']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] | "
                 f"{e['mean']:+.3f} [{e['ci_low']:+.3f}, {e['ci_high']:+.3f}] |")
    L += ["", f"Bootstrap: {nb} resamples, seed {ns}, percentile 95% CI; McNemar: exact two-sided binomial on discordant pairs.", ""]
    table = "\n".join(L) + "\n"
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
