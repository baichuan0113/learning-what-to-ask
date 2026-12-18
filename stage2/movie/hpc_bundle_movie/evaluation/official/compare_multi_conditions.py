"""CPU aggregation for an N-condition official-1000 evaluation (movie plan 18.3-18.4; port of circuit
evaluation/compare_multi_conditions.py): verify every condition has all 1000 row ids (same rows), build every
pairwise comparison (all 15 pairs for six conditions) with exact McNemar + paired bootstrap CIs of the Success@10
and norm-rank differences, tied/untied-optimum tables, the named key contrasts of plan 18.4; write
paired_comparison.json, overall_results.json and results_table.md.  Never overwrites a completed dir.
No expected ordering is encoded anywhere.

    python evaluation/official/compare_multi_conditions.py --config <yaml>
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

from interactive_environment import EXPECTED_ROWS  # noqa: E402
from metrics import (TIE_GROUPS, aggregate, bootstrap_ci, by_tie_group, mcnemar_exact, pair_records,  # noqa: E402
                     paired_bootstrap, paired_counts, tie_group)
from model_loader import conditions_of, display_of, resolve, teacher_source_of  # noqa: E402

# plan 18.4: (B, A, label) -- B is the compared condition, A the reference; every student vs base is added programmatically
KEY_CONTRASTS = [
    ("elbo_eig_student", "elbo_random_student", "value of EIG queries (same amortised ELBO posterior, random queries)"),
    ("elbo_eig_student", "elbo_unc_student", "EIG vs uncertainty sampling (same amortised ELBO posterior)"),
    ("particle_bayes_eig_student", "elbo_eig_student", "exact particle posterior vs amortised ELBO posterior (both EIG)"),
    ("llama31_70b_student", "elbo_eig_student", "strong LLM teacher (Llama-3.1-70B) vs Bayesian teacher (ELBO+EIG)"),
]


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


def key_contrasts_of(conds):
    out = [(c, "base", f"{c} vs Base (effect of distillation)") for c in conds if c != "base"]
    out += [(b, a, lab) for b, a, lab in KEY_CONTRASTS if a in conds and b in conds]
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
        recs[c] = sorted(read_jsonl(traj), key=lambda r: r["official_row_idx"])
        ids = [r["official_row_idx"] for r in recs[c]]
        if ids != list(range(EXPECTED_ROWS)):
            raise RuntimeError(f"STOP: condition {c} has {len(ids)} rows, expected exactly {EXPECTED_ROWS}")
    rows = {c: [(r["official_row_sha256"], r["theta_star"]) for r in recs[c]] for c in conds}
    if any(rows[c] != rows["base"] for c in conds):
        raise RuntimeError("STOP: official rows differ across conditions")
    nb, ns = cfg["bootstrap"]["samples"], cfg["bootstrap"]["seed"]
    comparisons = {}
    for a, b in itertools.combinations(conds, 2):
        comparisons[f"{b}_vs_{a}"] = {"a": a, "b": b, **compare_pair(recs[a], recs[b], nb, ns)}
    key = {}
    for b, a, label in key_contrasts_of(conds):
        k = f"{b}_vs_{a}"
        key[k] = {"label": label, "a": a, "b": b, **(comparisons[k] if k in comparisons else compare_pair(recs[a], recs[b], nb, ns))}
    conditions = {}
    for c in conds:
        m = by_tie_group(recs[c])
        conditions[c] = {"display": display_of(cfg, c), "teacher_source": teacher_source_of(cfg, c),
                         "overall": m["overall"], "by_tie_group": {g: m[g] for g in TIE_GROUPS if g in m},
                         "bootstrap": {"success_at_10": bootstrap_ci([float(bool(r["success_at_10"])) for r in recs[c]], nb, ns),
                                       "norm_rank": bootstrap_ci([float(r["norm_rank"]) for r in recs[c]], nb, ns),
                                       "norm_regret": bootstrap_ci([float(r["norm_regret"]) for r in recs[c]], nb, ns)}}
    overall = {"experiment_name": cfg["experiment_name"], "n_rows": EXPECTED_ROWS, "conditions_order": conds,
               "n_tied_optimum": sum(tie_group(r) == "tied_optimum" for r in recs["base"]),
               "conditions": conditions, "comparisons": comparisons, "key_contrasts": key,
               "bootstrap": {"samples": nb, "seed": ns}}

    L = [f"# Official-1000 results: {cfg['experiment_name']}", "",
         "| Condition | Teacher source | Success@10 [95% CI] | top-1 (Stage-1) | Norm rank | Norm regret | Final parse | Valid Q | Repeat | No pref | Distinct pairs | ref-EIG optimal | ref-EIG regret (nats) | Identified@10 |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in conds:
        a, bs = conditions[c]["overall"], conditions[c]["bootstrap"]
        L.append(f"| {display_of(cfg, c)} | {teacher_source_of(cfg, c)} | {ci_str(bs['success_at_10'])} | {fmt(a['top1_stage1'])} | "
                 f"{fmt(a['mean_norm_rank'])} | {fmt(a['mean_norm_regret'])} | {fmt(a['final_parse_rate'])} | {fmt(a['valid_question_rate'])} | "
                 f"{fmt(a['repeated_question_rate'])} | {fmt(a['no_preference_rate'])} | {fmt(a['distinct_pairs_per_episode'], 2)} | "
                 f"{fmt(a['ref_eig_optimal_rate'])} | {fmt(a['mean_ref_eig_regret_nats'])} | {fmt(a['identified_at_10_rate'])} |")
    L += ["", f"## By tied / untied optimum ({overall['n_tied_optimum']} official rows have a tied optimum)", "",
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

    L += ["", f"## Key contrasts (plan 18.4; same {EXPECTED_ROWS} official rows)", "",
          "| Contrast | " + hdr[0][2:], "|---" + hdr[1]]
    for k, v in key.items():
        L.append(f"| {v['label']} " + row(v))
    L += ["", f"## All paired comparisons ({len(comparisons)} pairs, same {EXPECTED_ROWS} official rows)", ""] + hdr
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
