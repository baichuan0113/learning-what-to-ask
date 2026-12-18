"""Teacher-behaviour sanity report (plan sections 21, 22, 35).

Writes master_trace_report.{json,md} and inventory_sampling_suggestion.json
(suggested Job-D weights -- NOT applied anywhere).  Exit code 2 if the
expected qualitative ordering (ELBO+EIG ~ Exact Bayes+EIG >> ELBO+Random in
query efficiency) is dramatically violated, so the pipeline stops before SFT
compilation.
"""

from __future__ import annotations

import argparse
import datetime
import os
import sys
from collections import Counter
from typing import Dict, List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from master_trace_schema import (BENCHMARK_QUERY_BUDGET, DIAGNOSTIC_TURNS,  # noqa: E402
                                 TEACHER_DISPLAY, TEACHERS, bank_info, inventory_label,
                                 official_manifest_info, read_jsonl, sha256_file,
                                 trace_path, write_json)

DEFAULT_OFFICIAL = os.path.join(HERE, "data", "circuit_decoding", "official_test_manifest.json")
CHECKPOINTS = [6, 12, BENCHMARK_QUERY_BUDGET, DIAGNOSTIC_TURNS]


def _mean_sem(x):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return {"mean": None, "sem": None, "n": 0}
    return {"mean": float(x.mean()), "sem": float(x.std(ddof=0) / np.sqrt(len(x))), "n": int(len(x))}


def summarize(recs: List[dict]) -> dict:
    b = BENCHMARK_QUERY_BUDGET
    succ = np.array([r["success_by_turn"] for r in recs], dtype=float)
    out = {"episodes": len(recs)}
    for c in CHECKPOINTS:
        out[f"success@{c}"] = _mean_sem(succ[:, c])
    out["bit_acc@18"] = _mean_sem([r["bit_acc_by_turn"][b] for r in recs])
    out["p_true@18"] = _mean_sem([r["p_true_by_turn"][b] for r in recs])
    out["entropy_bits@18"] = _mean_sem([r["entropy_bits_by_turn"][b] for r in recs])
    out["version_space@18"] = _mean_sem([r["n_consistent_by_turn"][b] for r in recs])
    out["tv_to_exact@18"] = _mean_sem([r["tv_to_exact_by_turn"][b] for r in recs])
    out["leaked_mass_peak"] = _mean_sem([max(r["leaked_mass_by_turn"]) for r in recs])
    st = np.array([r["stage1_stable_solve_turn_24"] for r in recs], dtype=float)
    out["stable_solve_turn_mean"] = _mean_sem(st)
    out["solved_by_18_frac"] = _mean_sem((st <= b).astype(float))
    out["oracle_agreement_t<=18"] = _mean_sem([np.mean(r["oracle_agreement_by_query"][:b]) for r in recs])
    out["exact_eig_regret_bits_t<=18"] = _mean_sem([np.mean(r["exact_eig_regret_bits_by_query"][:b]) for r in recs])
    out["exact_eig_chosen_bits_t<=18"] = _mean_sem([np.mean(r["exact_eig_chosen_bits_by_query"][:b]) for r in recs])
    out["wall_time_s"] = _mean_sem([r["wall_time_s"] for r in recs])
    return out


def fmt(ms, digits=3):
    if ms is None or ms.get("mean") is None:
        return "n/a"
    return f"{ms['mean']:.{digits}f} ± {ms['sem']:.{digits}f}"


def build_report(traces_dir: str, bank_dir: str, splits: List[str], teachers: List[str],
                 official_path: str) -> dict:
    bank = bank_info(bank_dir)
    off = official_manifest_info(official_path)
    rep = {"generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "active_bank": {k: v for k, v in bank.items()},
           "official_manifest": {k: v for k, v in off.items() if k != "official_theta_set"},
           "diagnostic_turns": DIAGNOSTIC_TURNS, "benchmark_query_budget": BENCHMARK_QUERY_BUDGET,
           "files": {}, "by_split": {}, "train_inventory_counts": {}}
    for split in splits:
        rep["by_split"][split] = {}
        for teacher in teachers:
            p = trace_path(traces_dir, split, teacher)
            recs = read_jsonl(p)
            rep["files"][f"{split}/{teacher}"] = {"path": os.path.abspath(p), "sha256": sha256_file(p), "records": len(recs)}
            by_inv: Dict[str, List[dict]] = {}
            for r in recs:
                by_inv.setdefault(inventory_label(r["inventory"]), []).append(r)
            rep["by_split"][split][teacher] = {
                "overall": summarize(recs),
                "by_inventory": {k: summarize(v) for k, v in sorted(by_inv.items())},
            }
            if split == "train" and teacher == teachers[0]:
                rep["train_inventory_counts"] = {k: len(v) for k, v in sorted(by_inv.items())}
    # ordering check (section 21)
    checks = {}
    if "train" in rep["by_split"] and all(t in rep["by_split"]["train"] for t in ("elbo_eig", "elbo_random", "exact_bayes_eig")):
        tr = rep["by_split"]["train"]
        s = {t: tr[t]["overall"]["success@18"]["mean"] for t in tr}
        st = {t: tr[t]["overall"]["stable_solve_turn_mean"]["mean"] for t in tr}
        checks["elbo_eig_vs_random_success@18"] = {"elbo_eig": s["elbo_eig"], "elbo_random": s["elbo_random"],
                                                   "ok": s["elbo_eig"] >= s["elbo_random"] - 0.02}
        checks["elbo_eig_vs_random_solve_turn"] = {"elbo_eig": st["elbo_eig"], "elbo_random": st["elbo_random"],
                                                   "ok": st["elbo_eig"] < st["elbo_random"]}
        checks["elbo_eig_vs_exact_success@18"] = {"elbo_eig": s["elbo_eig"], "exact_bayes_eig": s["exact_bayes_eig"],
                                                  "ok": abs(s["elbo_eig"] - s["exact_bayes_eig"]) <= 0.10}
        checks["exact_bayes_rarely_fails"] = {"exact_bayes_eig_success@18": s["exact_bayes_eig"],
                                              "ok": s["exact_bayes_eig"] >= 0.90}
    rep["ordering_checks"] = checks
    rep["ordering_ok"] = all(c["ok"] for c in checks.values()) if checks else None
    return rep


def sampling_suggestion(rep: dict) -> dict:
    counts = rep["train_inventory_counts"]
    n = sum(counts.values())
    k = len(counts)
    per_inv_weight = {inv: (n / (k * c)) for inv, c in counts.items()}     # per-row multiplier
    return {
        "purpose": "Suggested Job-D sampling weights for inventory balance. NOT applied to any pre-Job-D artifact.",
        "applied": False,
        "active_bank": rep["active_bank"]["bank_dirname"],
        "bank_manifest_hash": rep["active_bank"]["bank_manifest_hash"],
        "train_rows_per_inventory": counts,
        "natural_probability": {inv: c / n for inv, c in counts.items()},
        "target_probability": {inv: 1.0 / k for inv in counts},
        "per_row_weight_for_equal_inventory_probability": per_inv_weight,
        "note": ("Multiply each training row's sampling probability by the per-row weight of its inventory "
                 "(weights are normalised so the mean weight over the natural bank is 1.0). "
                 "Choosing natural vs inventory-balanced sampling is an explicit Job-D decision."),
    }


def to_markdown(rep: dict, suggestion: dict) -> str:
    L = []
    L.append("# Master Trace report (circuit_master_trace_v1)\n")
    L.append(f"Generated: {rep['generated_utc']}\n")
    ab = rep["active_bank"]
    L.append(f"- Active bank: `{ab['bank_dirname']}` (bank_name `{ab['bank_name']}`), "
             f"bank_manifest.json sha256 `{ab['bank_manifest_hash']}`")
    om = rep["official_manifest"]
    L.append(f"- Official test manifest: file sha256 `{om['official_manifest_file_sha256']}`, "
             f"exclusion-set sha256 `{om['official_manifest_sha256_field']}` ({om['official_num_rows']} rows)")
    L.append(f"- Diagnostic turns {rep['diagnostic_turns']}, benchmark query budget {rep['benchmark_query_budget']}; "
             f"one replicate (s = 0) per bank row.\n")
    L.append("## Trace files\n")
    L.append("| split/teacher | records | sha256 |\n|---|---:|---|")
    for k, v in rep["files"].items():
        L.append(f"| {k} | {v['records']} | `{v['sha256']}` |")
    keys = [("success@6", "Success@6"), ("success@12", "Success@12"), ("success@18", "Success@18"),
            ("success@24", "Success@24"), ("bit_acc@18", "Bit acc@18"), ("entropy_bits@18", "Entropy bits@18"),
            ("version_space@18", "Version space@18"), ("stable_solve_turn_mean", "Stable solve turn (24)"),
            ("solved_by_18_frac", "Solved by 18 (frac)"), ("oracle_agreement_t<=18", "Oracle agreement t<=18"),
            ("exact_eig_regret_bits_t<=18", "Exact-EIG regret bits t<=18"), ("tv_to_exact@18", "TV to exact@18"),
            ("wall_time_s", "Wall time/episode (s)")]
    for split, per_t in rep["by_split"].items():
        L.append(f"\n## Split `{split}`\n")
        teachers = list(per_t)
        L.append("| metric | " + " | ".join(TEACHER_DISPLAY.get(t, t) for t in teachers) + " |")
        L.append("|---|" + "---:|" * len(teachers))
        L.append("| episodes | " + " | ".join(str(per_t[t]["overall"]["episodes"]) for t in teachers) + " |")
        for k, name in keys:
            L.append(f"| {name} | " + " | ".join(fmt(per_t[t]["overall"].get(k)) for t in teachers) + " |")
        invs = sorted({inv for t in teachers for inv in per_t[t]["by_inventory"]})
        L.append(f"\n### By inventory (AND/OR/NOT), split `{split}`\n")
        L.append("| inventory | n | " + " | ".join(f"{TEACHER_DISPLAY.get(t, t)} Succ@18 / solve turn" for t in teachers) + " |")
        L.append("|---|---:|" + "---|" * len(teachers))
        for inv in invs:
            cells = []
            for t in teachers:
                s = per_t[t]["by_inventory"].get(inv)
                cells.append(f"{fmt(s['success@18'])} / {fmt(s['stable_solve_turn_mean'], 2)}" if s else "n/a")
            n = next((per_t[t]["by_inventory"][inv]["episodes"] for t in teachers if inv in per_t[t]["by_inventory"]), 0)
            L.append(f"| {inv} | {n} | " + " | ".join(cells) + " |")
    L.append("\n## Qualitative ordering check\n")
    L.append("Expected: ELBO+EIG ≈ Exact Bayes+EIG, and ELBO+EIG >> ELBO+Random in query efficiency.\n")
    for k, c in rep["ordering_checks"].items():
        L.append(f"- {k}: {'PASS' if c['ok'] else 'FAIL'} ({ {kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in c.items() if kk != 'ok'} })")
    L.append(f"\nOrdering OK: **{rep['ordering_ok']}**\n")
    L.append("## Inventory imbalance (train) and Job-D sampling suggestion\n")
    L.append("| inventory | train rows | natural p | suggested per-row weight (equal-inventory) |\n|---|---:|---:|---:|")
    for inv, c in suggestion["train_rows_per_inventory"].items():
        L.append(f"| {inv} | {c} | {suggestion['natural_probability'][inv]:.3f} | "
                 f"{suggestion['per_row_weight_for_equal_inventory_probability'][inv]:.3f} |")
    L.append("\nThese weights are written to `inventory_sampling_suggestion.json` and are **not applied** "
             "to any pre-Job-D artifact (plan section 35). No rows were duplicated or rebalanced.\n")
    L.append("## Note on the alternate bank\n")
    L.append("`episode_bank_main` (allocation = \"paper\") is the primary frozen Stage-2 dataset used here. "
             "The untouched alternate `episode_bank_main_poolweighted` better matches the official allocation "
             "frequencies for 3/3/1 and 1/5/2 and may be used later for an ablation; it was not used and the "
             "two banks were not merged (plan sections 6, 22).\n")
    L.append("Synthetic-bank numbers are not expected to equal the official 300-row Stage-1 numbers.\n")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces-dir", required=True, dest="traces_dir")
    ap.add_argument("--bank", default=os.path.join(HERE, "data", "circuit_decoding", "episode_bank_main"))
    ap.add_argument("--splits", default="train,val")
    ap.add_argument("--teachers", default=",".join(TEACHERS))
    ap.add_argument("--official", default=DEFAULT_OFFICIAL)
    ap.add_argument("--reports-dir", default=None, dest="reports_dir")
    ap.add_argument("--no-ordering-gate", action="store_true", dest="no_gate")
    args = ap.parse_args(argv)
    rep = build_report(args.traces_dir, args.bank, args.splits.split(","), args.teachers.split(","), args.official)
    sug = sampling_suggestion(rep)
    rd = args.reports_dir or os.path.join(args.traces_dir, "reports")
    write_json(os.path.join(rd, "master_trace_report.json"), rep)
    write_json(os.path.join(rd, "inventory_sampling_suggestion.json"), sug)
    with open(os.path.join(rd, "master_trace_report.md"), "w") as f:
        f.write(to_markdown(rep, sug))
    print(f"wrote master_trace_report.{{json,md}} + inventory_sampling_suggestion.json -> {rd}")
    for split, per_t in rep["by_split"].items():
        for t, v in per_t.items():
            o = v["overall"]
            print(f"  {split:5s} {t:16s} n={o['episodes']:5d} Succ@18={fmt(o['success@18'])} "
                  f"solve={fmt(o['stable_solve_turn_mean'], 2)} agree={fmt(o['oracle_agreement_t<=18'])}")
    print(f"  ordering_ok = {rep['ordering_ok']}")
    if rep["ordering_ok"] is False and not args.no_gate:
        print("  ORDERING CHECK FAILED -- stop before SFT compilation and diagnose (plan section 21)")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
