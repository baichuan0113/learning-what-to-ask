"""v2 CPU aggregation for an N-condition evaluation (copied from evaluation/official/compare_multi_conditions.py):
every condition must have all expected rows (same rows, whatever the protocol), all pairwise comparisons with exact
McNemar + paired bootstrap CIs, tied/untied tables, the key contrasts named in the config (cross-protocol contrasts
are labelled as such), plus a scratchpad-diagnostics table for v2-protocol conditions.  Never overwrites a completed dir.

    python evaluation/official_v2/compare_multi_conditions.py --config <yaml>
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)

from metrics import (TIE_GROUPS, aggregate, bootstrap_ci, by_tie_group, mcnemar_exact, pair_records,  # noqa: E402
                     paired_bootstrap, paired_counts, tie_group)
from model_loader import conditions_of, display_of, protocol_of, resolve, teacher_source_of  # noqa: E402


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def fmt(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def ci_str(b):
    return f"{b['mean']:.3f} [{b['ci_low']:.3f}, {b['ci_high']:.3f}]"


def compare_pair(a_recs, b_recs, nb, ns):
    """a = reference slot, b = compared slot (metrics.pair_records terms)."""
    pairs = pair_records(a_recs, b_recs)
    c = paired_counts(pairs)
    out = {"n_pairs": len(pairs), "counts": c,
           "mcnemar_exact": mcnemar_exact(c["b_only_correct"], c["a_only_correct"]),
           "bootstrap": paired_bootstrap(pairs, nb, ns), "by_tie_group": {}}
    for g in TIE_GROUPS:
        sub = [p for p in pairs if p["tie_group"] == g]
        if sub:
            cc = paired_counts(sub)
            out["by_tie_group"][g] = {"counts": cc, "mcnemar_exact": mcnemar_exact(cc["b_only_correct"], cc["a_only_correct"]),
                                      "success_diff_b_minus_a": (cc["b_only_correct"] - cc["a_only_correct"]) / cc["n"],
                                      "norm_rank_diff_b_minus_a": sum(p["b_norm_rank"] - p["a_norm_rank"] for p in sub) / len(sub)}
    return out


def key_contrasts_of(cfg, conds):
    """The config's key_contrasts: [[B, A, label], ...]; cross-protocol pairs get the protocols appended to the label."""
    out = []
    for b, a, lab in cfg.get("key_contrasts") or []:
        if a in conds and b in conds:
            pa, pb = protocol_of(cfg, a), protocol_of(cfg, b)
            if pa != pb:
                lab = f"{lab} [cross-protocol: {pb} vs {pa}]"
            out.append((b, a, lab))
    return out


def build(cfg_path: str, root: str, write: bool = True) -> dict:
    import yaml
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    conds = conditions_of(cfg)
    EXPECTED_ROWS = int(cfg["expected_rows"])
    recs = {}
    for c in conds:
        traj = os.path.join(root, c, "trajectories.jsonl")
        if not os.path.exists(traj):
            raise RuntimeError(f"STOP: missing {traj}")
        recs[c] = sorted(read_jsonl(traj), key=lambda r: r["official_row_idx"])
        ids = [r["official_row_idx"] for r in recs[c]]
        if ids != list(range(EXPECTED_ROWS)):
            raise RuntimeError(f"STOP: condition {c} has {len(ids)} rows, expected exactly {EXPECTED_ROWS}")
    rows = {c: [(r["official_row_sha256"], r["theta_star"]) for r in recs[c]] for c in conds}
    if any(rows[c] != rows[conds[0]] for c in conds):
        raise RuntimeError("STOP: evaluated rows differ across conditions")
    nb, ns = cfg["bootstrap"]["samples"], cfg["bootstrap"]["seed"]
    comparisons = {}
    for a, b in itertools.combinations(conds, 2):
        comparisons[f"{b}_vs_{a}"] = {"a": a, "b": b, **compare_pair(recs[a], recs[b], nb, ns)}
    key = {}
    for b, a, label in key_contrasts_of(cfg, conds):
        k = f"{b}_vs_{a}"
        key[k] = {"label": label, "a": a, "b": b, **(comparisons[k] if k in comparisons else compare_pair(recs[a], recs[b], nb, ns))}
    conditions = {}
    for c in conds:
        m = by_tie_group(recs[c])
        conditions[c] = {"display": display_of(cfg, c), "teacher_source": teacher_source_of(cfg, c), "protocol": protocol_of(cfg, c),
                         "overall": m["overall"], "by_tie_group": {g: m[g] for g in TIE_GROUPS if g in m},
                         "bootstrap": {"success_at_10": bootstrap_ci([float(bool(r["success_at_10"])) for r in recs[c]], nb, ns),
                                       "norm_rank": bootstrap_ci([float(r["norm_rank"]) for r in recs[c]], nb, ns),
                                       "norm_regret": bootstrap_ci([float(r["norm_regret"]) for r in recs[c]], nb, ns)}}
    overall = {"experiment_name": cfg["experiment_name"], "n_rows": EXPECTED_ROWS, "rows": dict(cfg["rows"]), "conditions_order": conds,
               "condition_protocols": {c: protocol_of(cfg, c) for c in conds},
               "n_tied_optimum": sum(tie_group(r) == "tied_optimum" for r in recs[conds[0]]),
               "conditions": conditions, "comparisons": comparisons, "key_contrasts": key,
               "bootstrap": {"samples": nb, "seed": ns}}

    src = cfg["rows"]["source"]
    L = [f"# Results ({src}, {EXPECTED_ROWS} rows): {cfg['experiment_name']}", "",
         "| Condition | Protocol | Teacher source | Success@10 [95% CI] | top-1 (Stage-1) | Norm rank | MTP success rate % = 100(1−norm rank) | Norm regret | Final parse | Valid Q | Repeat | No pref | Distinct pairs | ref-EIG optimal | ref-EIG regret (nats) | Identified@10 |",
         "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in conds:
        a, bs = conditions[c]["overall"], conditions[c]["bootstrap"]
        L.append(f"| {display_of(cfg, c)} | {protocol_of(cfg, c)} | {teacher_source_of(cfg, c)} | {ci_str(bs['success_at_10'])} | {fmt(a['top1_stage1'])} | "
                 f"{fmt(a['mean_norm_rank'])} | {fmt(a['mtp_success_rate_pct'], 1)} | {fmt(a['mean_norm_regret'])} | {fmt(a['final_parse_rate'])} | {fmt(a['valid_question_rate'])} | "
                 f"{fmt(a['repeated_question_rate'])} | {fmt(a['no_preference_rate'])} | {fmt(a['distinct_pairs_per_episode'], 2)} | "
                 f"{fmt(a['ref_eig_optimal_rate'])} | {fmt(a['mean_ref_eig_regret_nats'])} | {fmt(a['identified_at_10_rate'])} |")
    v2c = [c for c in conds if protocol_of(cfg, c) == "v2"]
    if v2c:
        L += ["", "## v2 scratchpad diagnostics (belief / scores are never scored; reference = 200k-particle posterior mean)", "",
              "| Condition | belief parsed (question turns) | final belief parsed | scores parsed | recommend = argmax(written scores) | argmax(written belief · x) is optimal | mean arithmetic error | belief L2 to ref @10 | belief L2 to truth @10 | ref mean L2 to truth @10 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for c in v2c:
            a = conditions[c]["overall"]
            L.append(f"| {display_of(cfg, c)} | {fmt(a['belief_ok_rate_questions'])} | {fmt(a['final_belief_ok_rate'])} | {fmt(a['scores_ok_rate'])} | "
                     f"{fmt(a['recommend_is_argmax_of_scores_rate'])} | {fmt(a['belief_argmax_is_optimal_rate'])} | {fmt(a['mean_arithmetic_error'], 4)} | "
                     f"{fmt(a['mean_belief_l2_to_ref_final'])} | {fmt(a['mean_belief_l2_to_truth_final'])} | {fmt(a['mean_ref_mean_l2_to_truth_final'])} |")
    L += ["", f"## By tied / untied optimum ({overall['n_tied_optimum']} rows have a tied optimum)", "",
          "| Condition | Optimum | N | Success@10 | top-1 (Stage-1) | Norm rank | Norm regret | Final parse | Valid Q | Repeat | ref-EIG optimal | ref-EIG regret (nats) | Identified@10 |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in conds:
        for g in TIE_GROUPS + ["overall"]:
            a = conditions[c]["overall"] if g == "overall" else conditions[c]["by_tie_group"].get(g)
            if a is None:
                continue
            L.append(f"| {display_of(cfg, c)} | {g} | {a['n_episodes']} | {fmt(a['success_at_10'])} | {fmt(a['top1_stage1'])} | "
                     f"{fmt(a['mean_norm_rank'])} | {fmt(a['mean_norm_regret'])} | {fmt(a['final_parse_rate'])} | {fmt(a['valid_question_rate'])} | "
                     f"{fmt(a['repeated_question_rate'])} | {fmt(a['ref_eig_optimal_rate'])} | {fmt(a['mean_ref_eig_regret_nats'])} | {fmt(a['identified_at_10_rate'])} |")
    hdr = ["| B vs A | both correct | B only | A only | both wrong | McNemar p | Success@10 diff (B − A) [95% CI] | Norm rank diff (B − A) [95% CI] | Norm regret diff (B − A) [95% CI] |",
           "|---|---:|---:|---:|---:|---:|---|---|---|"]

    def row(v):
        c, bs = v["counts"], v["bootstrap"]
        d, e, g = bs["success_diff_b_minus_a"], bs["norm_rank_diff_b_minus_a"], bs["norm_regret_diff_b_minus_a"]
        return (f"| {display_of(cfg, v['b'])} vs {display_of(cfg, v['a'])} | {c['both_correct']} | {c['b_only_correct']} | {c['a_only_correct']} | "
                f"{c['both_wrong']} | {v['mcnemar_exact']['p_value']:.3g} | {d['mean']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] | "
                f"{e['mean']:+.3f} [{e['ci_low']:+.3f}, {e['ci_high']:+.3f}] | {g['mean']:+.3f} [{g['ci_low']:+.3f}, {g['ci_high']:+.3f}] |")

    L += ["", f"## Key contrasts (config; same {EXPECTED_ROWS} rows)", "",
          "| Contrast | " + hdr[0][2:], "|---" + hdr[1]]
    for k, v in key.items():
        L.append(f"| {v['label']} " + row(v))
    L += ["", f"## All paired comparisons ({len(comparisons)} pairs, same {EXPECTED_ROWS} rows)", ""] + hdr
    for k, v in comparisons.items():
        L.append(row(v))
    L += ["", f"Bootstrap: {nb} resamples, seed {ns}, percentile 95% CI; McNemar: exact two-sided binomial "
          "(scipy.stats.binomtest) on discordant pairs. Success@10 is tie-aware (D10); norm rank = (rank − 1)/39; "
          "norm regret = (u_max − u_rec)/(u_max − u_min).", ""]
    table = "\n".join(L) + "\n"
    if write:
        with open(os.path.join(root, "paired_comparison.json"), "w") as f:
            json.dump({"comparisons": comparisons, "key_contrasts": key}, f, indent=1)
        with open(os.path.join(root, "overall_results.json"), "w") as f:
            json.dump(overall, f, indent=1)
        with open(os.path.join(root, "results_table.md"), "w") as f:
            f.write(table)
    return {"overall": overall, "comparisons": comparisons, "key_contrasts": key, "table": table}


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
