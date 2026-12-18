#!/usr/bin/env python
"""Deterministic tie-break student (circuit, action-only, official 300 rows) vs the paper's action-only Exact-Bayes+EIG and
ELBO+EIG students and the base model: profile, per-inventory success, failure split, validation loss per epoch, paired
contrasts (paired bootstrap 10,000, seed 0, exact McNemar).  CPU only.  Writes stage2/rebuttal/results/tiebreak_circuit.{json,md}."""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

BUNDLE = "/path/to/REPO_ROOT/stage2/circuit/hpc_bundle"
for p in (BUNDLE, os.path.join(BUNDLE, "evaluation")):
    sys.path.insert(0, p)
from metrics import mcnemar_exact, pair_records, paired_bootstrap, paired_counts  # noqa: E402

RUNS = {"base": "outputs/stage2_circuit/eval_official300_4cond_seed0/base",
        "exact_random": "outputs/stage2_circuit/eval_official300_4cond_seed0/exact_bayes_eig_student",
        "elbo_eig": "outputs/stage2_circuit/eval_official300_4cond_seed0/elbo_eig_student",
        "exact_lowidx": "outputs/stage2_circuit/eval_tiebreak_official300_seed0/exact_bayes_eig_lowidx_student"}
LABEL = {"base": "Base Llama-3.1-8B", "exact_random": "Exact Bayes+EIG, random tie-break (paper)", "elbo_eig": "ELBO+EIG (paper)",
         "exact_lowidx": "Exact Bayes+EIG, lowest-index tie-break (new)"}
TRAIN_OUT = {"exact_random": "outputs/stage2_circuit/exact_bayes_eig_llama31_8b_lora_seed0", "exact_lowidx": "outputs/stage2_circuit/exact_bayes_eig_lowidx_llama31_8b_lora_seed0"}
OUT = "/path/to/REPO_ROOT/stage2/rebuttal/results/tiebreak_circuit"


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def load(rel):
    with open(os.path.join(BUNDLE, rel, "trajectories.jsonl")) as f:
        return sorted((json.loads(l) for l in f if l.strip()), key=lambda r: r["official_row_idx"])


def inv(r):
    return "/".join(str(x) for x in r["inventory"])


def profile(recs):
    n = len(recs); succ = sum(bool(r["success_at_18"]) for r in recs)
    turns = [t for r in recs for t in r["turns"]]; valid = [t for t in turns if t.get("valid")]
    fails = [r for r in recs if not r["success_at_18"]]
    out = {"n": n, "success_at_18": succ / n, "success_ci": wilson(succ, n), "bit_accuracy": float(np.mean([r["bit_accuracy_at_18"] for r in recs])),
           "eig_optimal_rate": float(np.mean([bool(t.get("eig_optimal")) for t in valid])) if valid else None,
           "mean_eig_regret_bits": float(np.mean([t.get("eig_regret") or 0.0 for t in valid])) if valid else None,
           "identified_at_18": float(np.mean([r.get("version_space_size_final") == 1 for r in recs])),
           "invalid_turn_rate": float(np.mean([not t.get("valid") for t in turns])), "repeat_rate": float(np.mean([bool(t.get("repeated")) for t in turns])),
           "failures": len(fails), "failures_after_collapse": sum(1 for r in fails if r.get("version_space_size_final") == 1),
           "failures_before_collapse": sum(1 for r in fails if (r.get("version_space_size_final") or 0) > 1),
           "per_inventory": {}}
    for g in sorted({inv(r) for r in recs}):
        xs = [r for r in recs if inv(r) == g]; k = sum(bool(r["success_at_18"]) for r in xs)
        out["per_inventory"][g] = {"n": len(xs), "success_at_18": k / len(xs)}
    return out


def paired(a, b):
    pairs = pair_records(a, b); c = paired_counts(pairs); bs = paired_bootstrap(pairs, 10_000, 0)
    return {"n": c["n"], "b_only": c["student_only_correct"], "a_only": c["base_only_correct"], "both": c["both_correct"], "neither": c["both_wrong"],
            "mcnemar_p": mcnemar_exact(c["student_only_correct"], c["base_only_correct"]).get("p_value"), "diff_b_minus_a": bs["success_diff_student_minus_base"]}


def val_losses(rel):
    p = os.path.join(BUNDLE, rel, "metrics.json")
    if not os.path.exists(p):
        return None
    m = json.load(open(p)); ev = [(h.get("epoch"), h["eval_loss"]) for h in m.get("log_history", []) if "eval_loss" in h]
    return [round(v, 4) for _, v in ev]


def main():
    R = {k: load(v) for k, v in RUNS.items()}; prof = {k: profile(v) for k, v in R.items()}
    pairs = {"new vs Exact Bayes+EIG random tie-break (paper)": paired(R["exact_random"], R["exact_lowidx"]),
             "new vs ELBO+EIG (paper)": paired(R["elbo_eig"], R["exact_lowidx"]), "new vs base": paired(R["base"], R["exact_lowidx"])}
    losses = {k: val_losses(v) for k, v in TRAIN_OUT.items()}
    res = {"runs": RUNS, "profile": prof, "paired": pairs, "val_loss_per_epoch": losses}
    os.makedirs(os.path.dirname(OUT), exist_ok=True); json.dump(res, open(OUT + ".json", "w"), indent=1, default=float)
    L = ["# Circuit action-only students: Exact Bayes+EIG with lowest-index tie-breaking vs the paper's students (official 300 rows)", "",
         "| Student | Success@18 [Wilson 95%] | Bit acc | EIG-optimal | Mean EIG regret (bits) | Identified@18 | Failures (after / before collapse) | Invalid / repeat turn rate |", "|---|---|---|---|---|---|---|---|"]
    for k in ("base", "exact_random", "exact_lowidx", "elbo_eig"):
        p = prof[k]; eig = "n/a" if p["eig_optimal_rate"] is None else f"{p['eig_optimal_rate']:.3f}"; reg = "n/a" if p["mean_eig_regret_bits"] is None else f"{p['mean_eig_regret_bits']:.3f}"
        L.append(f"| {LABEL[k]} | {p['success_at_18']:.3f} [{p['success_ci'][0]:.3f}, {p['success_ci'][1]:.3f}] | {p['bit_accuracy']:.3f} | {eig} | {reg} | {p['identified_at_18']:.3f} | "
                 f"{p['failures']} ({p['failures_after_collapse']} / {p['failures_before_collapse']}) | {p['invalid_turn_rate']:.3f} / {p['repeat_rate']:.3f} |")
    invs = sorted(prof["exact_lowidx"]["per_inventory"])
    L += ["", "| Success@18 per gate inventory (AND/OR/NOT) | " + " | ".join(invs) + " |", "|---|" + "---|" * len(invs)]
    for k in ("exact_random", "exact_lowidx", "elbo_eig"):
        L.append(f"| {LABEL[k]} | " + " | ".join(f"{prof[k]['per_inventory'][g]['success_at_18']:.3f} (n={prof[k]['per_inventory'][g]['n']})" for g in invs) + " |")
    L += ["", "| Paired contrast (identical episodes) | diff [paired bootstrap 95%] | discordant (new only / other only) | exact McNemar p |", "|---|---|---|---|"]
    for k, v in pairs.items():
        d = v["diff_b_minus_a"]; L.append(f"| {k} | {d['mean']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] | {v['b_only']} / {v['a_only']} | {v['mcnemar_p']:.3g} |")
    L += ["", f"Validation loss per epoch: random tie-break (paper) {losses['exact_random']}; lowest-index tie-break (new) {losses['exact_lowidx']}."]
    open(OUT + ".md", "w").write("\n".join(L) + "\n"); print("\n".join(L)); return 0


if __name__ == "__main__":
    sys.exit(main())
