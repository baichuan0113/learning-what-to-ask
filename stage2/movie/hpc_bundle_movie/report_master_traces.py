"""Teacher-behaviour report on the Master Traces (plan section 12.7).  Writes
master_trace_report.{json,md}.  Exit 2 if the lenient qualitative ordering is violated
(ELBO+EIG >= ELBO+Random - 0.02 in Success@10; Particle-Bayes+EIG >= ELBO+EIG - 0.05; every teacher >= 0.15)
unless --no-ordering-gate.
"""

from __future__ import annotations

import argparse
import datetime
import os
import sys
from typing import Dict, List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from master_trace_schema import (BUDGET, TEACHER_DISPLAY, TEACHERS, bank_info, official_manifest_info,  # noqa: E402
                                 read_jsonl, sha256_file, trace_path, write_json)


def _ms(x):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return {"mean": None, "sem": None, "n": 0}
    return {"mean": float(x.mean()), "sem": float(x.std(ddof=0) / np.sqrt(len(x))), "n": int(len(x))}


def summarize(recs: List[dict]) -> dict:
    out = {"episodes": len(recs),
           "success@10": _ms([r["success_at_10"] for r in recs]),
           "top1_stage1@10": _ms([r["top1_stage1_at_10"] for r in recs]),
           "norm_rank@10": _ms([r["norm_rank_at_10"] for r in recs]),
           "norm_regret@10": _ms([r["norm_regret_at_10"] for r in recs]),
           "rank_true_best@10": _ms([r["metrics_by_turn"]["rank_true_best"][BUDGET] for r in recs]),
           "ndcg5@10": _ms([r["metrics_by_turn"]["ndcg5"][BUDGET] for r in recs]),
           "cos@10": _ms([r["metrics_by_turn"]["cos"][BUDGET] for r in recs]),
           "pred_std@10": _ms([r["metrics_by_turn"]["pred_std"][BUDGET] for r in recs]),
           "top1_by_turn": [float(np.mean([r["metrics_by_turn"]["top1"][t] for r in recs])) for t in range(BUDGET + 1)],
           "valid_question_rate": _ms([r["rates"]["valid_question_rate"] for r in recs]),
           "repeated_question_rate": _ms([r["rates"]["repeated_question_rate"] for r in recs]),
           "no_preference_rate": _ms([r["rates"]["no_preference_rate"] for r in recs]),
           "wall_time_s": _ms([r["wall_time_s"] for r in recs])}
    if recs and "diagnostics" in recs[0]:
        out["ref_eig_optimal_rate"] = _ms([np.mean(r["diagnostics"]["ref_eig_optimal_by_query"]) for r in recs])
        out["ref_eig_regret_nats"] = _ms([np.mean(r["diagnostics"]["ref_eig_regret_nats_by_query"]) for r in recs])
        out["ref_p_best@10"] = _ms([r["diagnostics"]["ref_p_best_by_turn"][BUDGET] for r in recs])
        out["ref_p_best_by_turn"] = [float(np.mean([r["diagnostics"]["ref_p_best_by_turn"][t] for r in recs])) for t in range(BUDGET + 1)]
    fq = {}
    for r in recs:
        i, j, _ = r["interactions"][0]
        fq[f"{min(i, j)}-{max(i, j)}"] = fq.get(f"{min(i, j)}-{max(i, j)}", 0) + 1
    out["first_question_top3"] = sorted(fq.items(), key=lambda kv: -kv[1])[:3]
    return out


def fmt(ms, digits=3):
    if ms is None or ms.get("mean") is None:
        return "n/a"
    return f"{ms['mean']:.{digits}f} ± {ms['sem']:.{digits}f}"


def build_report(traces_dir: str, bank_dir: str, splits: List[str], teachers: List[str], official_path) -> dict:
    bank = bank_info(bank_dir)
    off = official_manifest_info(official_path)
    rep = {"generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "active_bank": bank, "official_manifest": {k: v for k, v in off.items() if not k.endswith("_set")},
           "question_budget": BUDGET, "files": {}, "by_split": {}}
    for split in splits:
        rep["by_split"][split] = {}
        for teacher in teachers:
            p = trace_path(traces_dir, split, teacher)
            recs = read_jsonl(p)
            rep["files"][f"{split}/{teacher}"] = {"path": os.path.abspath(p), "sha256": sha256_file(p), "records": len(recs)}
            rep["by_split"][split][teacher] = {"overall": summarize(recs)}
    checks = {}
    if "train" in rep["by_split"]:
        tr = rep["by_split"]["train"]
        s = {t: tr[t]["overall"]["success@10"]["mean"] for t in tr}
        if "elbo_eig" in s and "elbo_random" in s:
            checks["elbo_eig_vs_random"] = {"elbo_eig": s["elbo_eig"], "elbo_random": s["elbo_random"], "ok": s["elbo_eig"] >= s["elbo_random"] - 0.02}
        if "particle_bayes_eig" in s and "elbo_eig" in s:
            checks["particle_vs_elbo_eig"] = {"particle": s["particle_bayes_eig"], "elbo_eig": s["elbo_eig"], "ok": s["particle_bayes_eig"] >= s["elbo_eig"] - 0.05}
        checks["all_above_chance"] = {"min_success": min(s.values()), "ok": min(s.values()) >= 0.15}
    rep["ordering_checks"] = checks
    rep["ordering_ok"] = all(c["ok"] for c in checks.values()) if checks else None
    return rep


def to_markdown(rep: dict) -> str:
    L = ["# Master Trace report (movie_master_trace_v1)\n", f"Generated: {rep['generated_utc']}\n"]
    ab, om = rep["active_bank"], rep["official_manifest"]
    L.append(f"- Active bank: `{ab['bank_dirname']}` (bank_name `{ab['bank_name']}`), bank_manifest.json sha256 `{ab['bank_manifest_hash']}`")
    L.append(f"- Official manifest: file sha256 `{om['official_manifest_file_sha256']}`, manifest sha256 `{om['official_manifest_sha256_field']}` ({om['official_num_rows']} rows)")
    L.append(f"- Question budget {rep['question_budget']}; one replicate per bank row; deterministic user (paper protocol); "
             "reference-posterior diagnostics: 200 000 grid particles, seed 0, tau 0.1.\n")
    L.append("## Trace files\n\n| split/teacher | records | sha256 |\n|---|---:|---|")
    for k, v in rep["files"].items():
        L.append(f"| {k} | {v['records']} | `{v['sha256']}` |")
    keys = [("success@10", "Success@10 (tie-aware)"), ("top1_stage1@10", "top1 (Stage-1 def.)"), ("norm_rank@10", "norm. rank of rec."),
            ("norm_regret@10", "norm. regret"), ("rank_true_best@10", "rank of true best"), ("ndcg5@10", "NDCG@5"),
            ("cos@10", "cos(mu, theta*)"), ("pred_std@10", "pred. std"), ("ref_eig_optimal_rate", "ref-EIG optimal rate"),
            ("ref_eig_regret_nats", "ref-EIG regret (nats)"), ("ref_p_best@10", "ref posterior mass on true best @10"),
            ("valid_question_rate", "valid-question rate"), ("repeated_question_rate", "repeat rate"),
            ("no_preference_rate", "No-Preference rate"), ("wall_time_s", "wall time / episode (s)")]
    for split, per_t in rep["by_split"].items():
        L.append(f"\n## Split `{split}`\n")
        teachers = list(per_t)
        L.append("| metric | " + " | ".join(TEACHER_DISPLAY.get(t, t) for t in teachers) + " |")
        L.append("|---|" + "---:|" * len(teachers))
        L.append("| episodes | " + " | ".join(str(per_t[t]["overall"]["episodes"]) for t in teachers) + " |")
        for k, name in keys:
            L.append(f"| {name} | " + " | ".join(fmt(per_t[t]["overall"].get(k)) for t in teachers) + " |")
        L.append("| top-1 by turn (t=0..10) | " + " | ".join("/".join(f"{v:.2f}" for v in per_t[t]["overall"]["top1_by_turn"]) for t in teachers) + " |")
        L.append("| first question (top 3 pairs) | " + " | ".join(str(per_t[t]["overall"]["first_question_top3"]) for t in teachers) + " |")
    L.append("\n## Qualitative ordering check (lenient sanity gate)\n")
    for k, c in rep["ordering_checks"].items():
        L.append(f"- {k}: {'PASS' if c['ok'] else 'FAIL'} ({ {kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in c.items() if kk != 'ok'} })")
    L.append(f"\nOrdering OK: **{rep['ordering_ok']}**\n")
    L.append("Synthetic-bank numbers are not expected to equal the official-row numbers (see teacher_reference/report.md).\n")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces-dir", required=True, dest="traces_dir")
    ap.add_argument("--bank", default=os.path.join(HERE, "data", "movie_recommendation", "episode_bank_main"))
    ap.add_argument("--splits", default="train,val,synthetic_test")
    ap.add_argument("--teachers", default=",".join(TEACHERS))
    ap.add_argument("--official", default=None)
    ap.add_argument("--reports-dir", default=None, dest="reports_dir")
    ap.add_argument("--no-ordering-gate", action="store_true", dest="no_gate")
    args = ap.parse_args(argv)
    rep = build_report(args.traces_dir, args.bank, args.splits.split(","), args.teachers.split(","), args.official)
    rd = args.reports_dir or os.path.join(args.traces_dir, "reports")
    write_json(os.path.join(rd, "master_trace_report.json"), rep)
    with open(os.path.join(rd, "master_trace_report.md"), "w") as f:
        f.write(to_markdown(rep))
    print(f"wrote master_trace_report.{{json,md}} -> {rd}")
    for split, per_t in rep["by_split"].items():
        for t, v in per_t.items():
            o = v["overall"]
            print(f"  {split:14s} {t:18s} n={o['episodes']:5d} Success@10={fmt(o['success@10'])} rank={fmt(o['norm_rank@10'])} "
                  f"eig_opt={fmt(o.get('ref_eig_optimal_rate'))} wall={fmt(o['wall_time_s'], 1)}")
    print(f"  ordering_ok = {rep['ordering_ok']}")
    if rep["ordering_ok"] is False and not args.no_gate:
        print("  ORDERING CHECK FAILED -- stop before SFT compilation and diagnose")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
