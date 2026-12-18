"""CPU aggregation for an N-condition Word Guess evaluation: every condition must have all expected rows; all pairwise
comparisons (attempts: paired bootstrap + Wilcoxon; Success@3/@5: exact McNemar); the key contrasts named in the config;
scratchpad diagnostics; reference lines (Stage-1 teachers).  Never overwrites a completed dir.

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
from metrics import aggregate, bootstrap_ci, compare_pair  # noqa: E402
from model_loader import conditions_of, display_of, resolve, teacher_source_of  # noqa: E402


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def fmt(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and x != x) else f"{x:.{nd}f}"


def ci_str(b, nd=3):
    return f"{b['mean']:.{nd}f} [{b['ci_low']:.{nd}f}, {b['ci_high']:.{nd}f}]"


def reference_lines(cfg: dict) -> list:
    """Teacher reference rows: cfg['reference_lines'] (Stage-1 official numbers) or, for synthetic_test rows, the master-trace QC."""
    refs = list(cfg.get("reference_lines") or [])
    if cfg["rows"]["source"] == "synthetic_test":
        qc = os.path.join(resolve(cfg["rows"]["bank_dir"]), "..", "master_traces", "qc.json")
        if os.path.exists(qc):
            q = json.load(open(qc))
            for t, ss in q["teachers"].items():
                s = ss.get("synthetic_test")
                if s:
                    refs.append({"name": f"teacher {t} (synthetic_test, master traces)", "mean_attempts": s["mean_attempts"],
                                 "success_at_3": s["success_at_3"], "success_at_5": s["success_at_5"], "note": "same 400 synthetic rows"})
    return refs


def build(cfg_path: str, root: str, write: bool = True) -> dict:
    import yaml
    cfg = yaml.safe_load(open(cfg_path))
    conds = conditions_of(cfg)
    N = int(cfg["expected_rows"])
    recs = {}
    for c in conds:
        traj = os.path.join(root, c, "trajectories.jsonl")
        if not os.path.exists(traj):
            raise RuntimeError(f"STOP: missing {traj}")
        recs[c] = sorted(read_jsonl(traj), key=lambda r: r["row_idx"])
        if [r["row_idx"] for r in recs[c]] != list(range(N)):
            raise RuntimeError(f"STOP: condition {c} has {len(recs[c])} rows, expected exactly {N}")
    rows = {c: [r["row_sha256"] for r in recs[c]] for c in conds}
    if any(rows[c] != rows[conds[0]] for c in conds):
        raise RuntimeError("STOP: evaluated rows differ across conditions")
    nb, ns = cfg["bootstrap"]["samples"], cfg["bootstrap"]["seed"]
    comparisons = {f"{b}_vs_{a}": {"a": a, "b": b, **compare_pair(recs[a], recs[b], nb, ns)} for a, b in itertools.combinations(conds, 2)}
    key = {}
    for b, a, label in cfg.get("key_contrasts") or []:
        if a in conds and b in conds:
            k = f"{b}_vs_{a}"
            key[k] = {"label": label, "a": a, "b": b, **(comparisons[k] if k in comparisons else compare_pair(recs[a], recs[b], nb, ns))}
    conditions = {}
    for c in conds:
        m = json.load(open(os.path.join(root, c, "metrics.json")))
        conditions[c] = {"display": display_of(cfg, c), "teacher_source": teacher_source_of(cfg, c), "overall": m["overall"], "bootstrap": m["bootstrap"]}
    overall = {"experiment_name": cfg["experiment_name"], "n_rows": N, "rows": dict(cfg["rows"]), "conditions_order": conds, "conditions": conditions,
               "comparisons": comparisons, "key_contrasts": key, "reference_lines": reference_lines(cfg), "bootstrap": {"samples": nb, "seed": ns}}
    src = cfg["rows"]["source"]
    L = [f"# Results ({src}, {N} rows): {cfg['experiment_name']}", "",
         "| Condition | Teacher source | Mean attempts [95% CI] | Median | S@1 | S@2 | S@3 | S@5 | S@10 | S@40 | Invalid | Repeat | Attempt in exact set | exact-EIG optimal | EIG regret (nats) | Commit taken |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in conds:
        a, bs = conditions[c]["overall"], conditions[c]["bootstrap"]
        s = a["success_at"]
        L.append(f"| {display_of(cfg, c)} | {teacher_source_of(cfg, c)} | {ci_str(bs['mean_attempts'])} | {fmt(a['median_attempts'], 0)} | {fmt(s['1'])} | {fmt(s['2'])} | {fmt(s['3'])} | "
                 f"{fmt(s['5'])} | {fmt(s['10'])} | {fmt(s['40'])} | {fmt(a['invalid_attempt_rate'])} | {fmt(a['repeated_guess_rate'])} | {fmt(a['attempt_in_exact_set_rate'])} | "
                 f"{fmt(a['exact_eig_optimal_rate'])} | {fmt(a['mean_exact_eig_regret_nats'])} | {fmt(a['commit_taken_rate'])} |")
    for r in overall["reference_lines"]:
        L.append(f"| {r['name']} | reference | {fmt(r['mean_attempts'])} | | | | {fmt(r.get('success_at_3'))} | {fmt(r.get('success_at_5'))} | | | | | | | | |")
    L += ["", "## Scratchpad diagnostics (the <candidates> line is never scored; reference = exact consistent set)", "",
          "| Condition | candidates tag present | parsed | equals exact set | Jaccard | secret retained | attempt in written set | raw output canonical | truncated outputs |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in conds:
        a = conditions[c]["overall"]
        L.append(f"| {display_of(cfg, c)} | {fmt(a['candidates_tag_rate'])} | {fmt(a['candidates_parsed_rate'])} | {fmt(a['candidates_equal_exact_rate'])} | {fmt(a['candidates_jaccard_mean'])} | "
                 f"{fmt(a['secret_in_candidates_rate'])} | {fmt(a['attempt_in_candidates_rate'])} | {fmt(a['raw_output_canonical_rate'])} | {fmt(a['truncated_output_rate'])} |")
    if any(conditions[c]["overall"].get("v2_turns") for c in conds):
        L += ["", "## v2 letter-scratchpad diagnostics (protocol-v2 conditions; turn >= 2 lines judged against the exact rule on the previous guess and feedback)", "",
              "| Condition | v2 turns | format ok | feedback line correct | check verdict accuracy | check reason exact | check covers previous list | ok-words == candidates |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for c in conds:
            a = conditions[c]["overall"]
            if not a.get("v2_turns"):
                continue
            L.append(f"| {display_of(cfg, c)} | {a['v2_turns']} | {fmt(a['v2_format_ok_rate'])} | {fmt(a['v2_feedback_line_correct_rate'])} | {fmt(a['v2_check_verdict_accuracy_mean'])} | "
                     f"{fmt(a['v2_check_reason_exact_mean'])} | {fmt(a['v2_check_covers_previous_rate'])} | {fmt(a['v2_check_ok_equals_candidates_rate'])} |")
    L += ["", "## Attempts distribution (episodes per attempt count; unsolved = 40)", ""]
    for c in conds:
        L.append(f"- {display_of(cfg, c)}: " + ", ".join(f"{k}: {v}" for k, v in conditions[c]["overall"]["attempts_hist"].items()))
    hdr = ["| B vs A | attempts diff (B − A) [95% CI] | cluster CI | B fewer / more / tie | Wilcoxon p | S@3 B only / A only | McNemar p (S@3) | S@5 B only / A only | McNemar p (S@5) |",
           "|---|---|---|---|---:|---|---:|---|---:|"]

    def row(v):
        d, cc = v["bootstrap"]["attempts_diff_b_minus_a"], v["bootstrap"]["attempts_diff_cluster_ci"]
        at = v["attempts"]
        s3, s5 = v["success"]["3"], v["success"]["5"]
        return (f"| {display_of(cfg, v['b'])} vs {display_of(cfg, v['a'])} | {d['mean']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] | [{cc['ci_low']:+.3f}, {cc['ci_high']:+.3f}] | "
                f"{at['b_fewer']} / {at['b_more']} / {at['tie']} | {at['wilcoxon']['p_value']:.3g} | {s3['counts']['b_only_correct']} / {s3['counts']['a_only_correct']} | "
                f"{s3['mcnemar_exact']['p_value']:.3g} | {s5['counts']['b_only_correct']} / {s5['counts']['a_only_correct']} | {s5['mcnemar_exact']['p_value']:.3g} |")
    L += ["", f"## Key contrasts (config; same {N} rows)", "", "| Contrast " + hdr[0], "|---" + hdr[1]]
    for k, v in key.items():
        L.append(f"| {v['label']} " + row(v))
    L += ["", f"## All paired comparisons ({len(comparisons)} pairs)", ""] + hdr
    for v in comparisons.values():
        L.append(row(v))
    L += ["", f"Bootstrap: {nb} resamples, seed {ns}, percentile 95% CI (cluster CI resamples vocabularies); Wilcoxon: two-sided signed-rank on non-zero paired "
          "attempt differences; McNemar: exact two-sided binomial on discordant pairs. Attempts count every turn (invalid and repeated included); unsolved = 40.", ""]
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
    cfg = yaml.safe_load(open(args.config))
    root = resolve(cfg["output_dir"])
    if os.path.exists(os.path.join(root, "overall_results.json")):
        raise RuntimeError(f"STOP: {root}/overall_results.json exists; completed evaluation dirs are immutable")
    res = build(args.config, root, write=True)
    print(res["table"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
