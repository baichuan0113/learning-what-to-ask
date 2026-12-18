#!/usr/bin/env python
"""Token-matched uninformative-belief CONTROL (circuit, Exact-Bayes+EIG, official 300 rows): pair the control student with the
paper's action-only student (A), belief-scratchpad student (B) and base on identical episodes; failure profile; belief
diagnostics.  CPU only (paired bootstrap 10,000).  Writes stage2/rebuttal/results/control_uninfbelief_circuit.{json,md}.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

BUNDLE = "/path/to/REPO_ROOT/stage2/circuit/hpc_bundle"
for p in (BUNDLE, os.path.join(BUNDLE, "evaluation"), os.path.join(BUNDLE, "evaluation", "official_v2")):
    if p not in sys.path:
        sys.path.insert(0, p)
from metrics import mcnemar_exact, pair_records, paired_bootstrap, paired_counts  # noqa: E402  (evaluation/metrics.py, frozen v1)

RUNS = {"base": "outputs/stage2_circuit/eval_official300_4cond_seed0/base",
        "A": "outputs/stage2_circuit/eval_official300_4cond_seed0/exact_bayes_eig_student",
        "B": "outputs/stage2_circuit/eval_official300_v2_3cond_seed0/exact_bayes_eig_v2_student",
        "C": "outputs/stage2_circuit/eval_control_official300_uninfbelief_seed0/exact_bayes_eig_v2_uninfbelief_student"}
LABEL = {"base": "Base Llama-3.1-8B", "A": "A: action-only", "B": "B: belief scratchpad", "C": "C: uninformative belief line (control)"}
OUT = "/path/to/REPO_ROOT/stage2/rebuttal/results/control_uninfbelief_circuit"


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def load(rel):
    with open(os.path.join(BUNDLE, rel, "trajectories.jsonl")) as f:
        return sorted((json.loads(l) for l in f if l.strip()), key=lambda r: r["official_row_idx"])


def profile(recs):
    n = len(recs); succ = sum(bool(r["success_at_18"]) for r in recs)
    turns = [t for r in recs for t in r["turns"]]
    valid = [t for t in turns if t.get("valid")]
    fails = [r for r in recs if not r["success_at_18"]]
    out = {"n": n, "success_at_18": succ / n, "success_ci": wilson(succ, n), "bit_accuracy": float(np.mean([r["bit_accuracy_at_18"] for r in recs])),
           "eig_optimal_rate": float(np.mean([bool(t.get("eig_optimal")) for t in valid])) if valid else None,
           "invalid_turn_rate": float(np.mean([not t.get("valid") for t in turns])), "repeat_rate": float(np.mean([bool(t.get("repeated")) for t in turns])),
           "final_parse_rate": float(np.mean([bool(r["final_parse_success"]) for r in recs])),
           "failures": len(fails), "failures_after_collapse": sum(1 for r in fails if r.get("version_space_size_final") == 1),
           "failures_before_collapse": sum(1 for r in fails if (r.get("version_space_size_final") or 0) > 1),
           "mean_wrong_bits_in_failures": float(np.mean([24 * (1 - r["bit_accuracy_at_18"]) for r in fails])) if fails else None}
    if any(r.get("final_belief_present") for r in recs):
        bel = [t["belief_values"] for r in recs for t in r["turns"] if t.get("belief_values")]
        out.update({"final_belief_ok_rate": float(np.mean([bool(r.get("final_belief_ok")) for r in recs])),
                    "final_belief_mae_vs_exact": float(np.nanmean([r["final_belief_mae_exact"] for r in recs if r.get("final_belief_mae_exact") is not None])),
                    "guess_consistent_with_belief_rate": float(np.mean([bool(r.get("guess_consistent_with_belief")) for r in recs])),
                    "belief_lines_all_0.50": float(np.mean([all(abs(x - 0.5) < 1e-9 for x in b) for b in bel])) if bel else None,
                    "belief_mae_vs_exact_all_turns": float(np.nanmean([t["belief_mae_exact"] for r in recs for t in r["turns"] if t.get("belief_mae_exact") is not None]))})
    return out


def paired(a, b):
    pairs = pair_records(a, b); c = paired_counts(pairs); bs = paired_bootstrap(pairs, 10_000, 0)
    return {"n": c["n"], "both_correct": c["both_correct"], "b_only": c["student_only_correct"], "a_only": c["base_only_correct"], "both_wrong": c["both_wrong"],
            "mcnemar_p": mcnemar_exact(c["student_only_correct"], c["base_only_correct"]).get("p_value"),
            "diff_b_minus_a": bs["success_diff_student_minus_base"]}


def fmt_ci(d):
    lo, hi = d["ci_low"], d["ci_high"]
    return f"{d['mean']:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def main():
    R = {k: load(v) for k, v in RUNS.items()}
    prof = {k: profile(v) for k, v in R.items()}
    pairs = {"C vs A (control − action-only)": paired(R["A"], R["C"]), "B vs C (scratchpad − control)": paired(R["C"], R["B"]),
             "B vs A (scratchpad − action-only)": paired(R["A"], R["B"]), "C vs base": paired(R["base"], R["C"])}
    res = {"runs": RUNS, "profile": prof, "paired": pairs}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT + ".json", "w") as f:
        json.dump(res, f, indent=1, default=float)
    L = ["# Circuit control: token-matched uninformative belief line (Exact-Bayes+EIG teacher, Llama-3.1-8B seed 0, official 300 rows)", "",
         "| Condition | Success@18 [Wilson 95%] | Bit acc | EIG-optimal queries | Failures (after / before collapse) | Final belief MAE vs exact | Guess = belief |",
         "|---|---|---|---|---|---|---|"]
    for k in ("base", "A", "C", "B"):
        p = prof[k]
        eig = "n/a" if p["eig_optimal_rate"] is None else f"{p['eig_optimal_rate']:.3f}"
        mae = p.get("final_belief_mae_vs_exact"); cons = p.get("guess_consistent_with_belief_rate")
        L.append(f"| {LABEL[k]} | {p['success_at_18']:.3f} [{p['success_ci'][0]:.3f}, {p['success_ci'][1]:.3f}] | {p['bit_accuracy']:.3f} | "
                 f"{eig} | {p['failures']} ({p['failures_after_collapse']} / {p['failures_before_collapse']}) | "
                 f"{'n/a' if mae is None else f'{mae:.3f}'} | {'n/a' if cons is None else f'{cons:.3f}'} |")
    L += ["", "| Paired contrast (identical episodes) | diff [paired bootstrap 95%] | discordant (b only / a only) | exact McNemar p |", "|---|---|---|---|"]
    for k, v in pairs.items():
        L.append(f"| {k} | {fmt_ci(v['diff_b_minus_a'])} | {v['b_only']} / {v['a_only']} | {v['mcnemar_p']:.3g} |")
    if "belief_lines_all_0.50" in prof["C"]:
        c050 = prof["C"]["belief_lines_all_0.50"]; cm = prof["C"]["belief_mae_vs_exact_all_turns"]; bm = prof["B"].get("belief_mae_vs_exact_all_turns", float("nan"))
        L += ["", f"Control belief lines equal to the constant 0.50 line: {c050:.3f} of turns; belief MAE vs the exact posterior over all turns: control {cm:.3f}, scratchpad {bm:.3f}."]
    with open(OUT + ".md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
