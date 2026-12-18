"""Teacher-quality + compute report for the 70B Master Traces (plan sections 12.7, 16.4).

    python teacher_70b/report_70b_teacher.py --config teacher_70b/configs/llama31_70b_instruct_teacher.yaml

Writes <traces_dir>/reports/master_trace_70b_report.{json,md} and
teacher_70b/docs/stage2_movie_70b_teacher_data_report.md.  Per split: Success@10
(tie-aware), Stage-1 top1, normalised rank / regret of the recommendation, ref-EIG
optimal rate / regret (nats), posterior mass on the true best @10 (p_best), valid /
repeat / No-Preference rates, first-question distribution, wall time, tokens; and the
same quantities for the Bayesian teachers on the same episodes when their traces exist.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from typing import Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from common import (TEACHER_DISPLAY_NAME, load_config, reference_trace_file, reports_dir, trace_file, utc_now)  # noqa: E402
from master_trace_schema import BUDGET, TEACHER_DISPLAY, read_jsonl, write_json  # noqa: E402


def _ms(xs) -> dict:
    x = np.asarray([v for v in xs if v is not None], dtype=float)
    if len(x) == 0:
        return {"mean": None, "sem": None, "n": 0}
    return {"mean": float(x.mean()), "sem": float(x.std(ddof=0) / np.sqrt(len(x))), "n": int(len(x))}


def summarize(recs: List[dict], b: int = BUDGET) -> dict:
    """Single-recommendation metrics + behavioural rates + diagnostics (works for the 70B and the Bayesian traces)."""
    out = {"episodes": len(recs),
           "success@10": _ms(r["success_at_10"] for r in recs),
           "top1_stage1@10": _ms(r["top1_stage1_at_10"] for r in recs),
           "norm_rank@10": _ms(r["norm_rank_at_10"] for r in recs),
           "norm_regret@10": _ms(r["norm_regret_at_10"] for r in recs),
           "rank@10": _ms(r["rank_at_10"] for r in recs),
           "valid_question_rate": _ms(r["rates"]["valid_question_rate"] for r in recs),
           "repeated_question_rate": _ms(r["rates"]["repeated_question_rate"] for r in recs),
           "no_preference_rate": _ms(r["rates"]["no_preference_rate"] for r in recs),
           "wall_time_s": _ms(r["wall_time_s"] for r in recs)}
    if recs and all("diagnostics" in r for r in recs):
        out["ref_eig_optimal_rate"] = _ms(np.mean(r["diagnostics"]["ref_eig_optimal_by_query"]) for r in recs)
        out["ref_eig_regret_nats"] = _ms(np.mean(r["diagnostics"]["ref_eig_regret_nats_by_query"]) for r in recs)
        out["ref_eig_chosen_nats"] = _ms(np.mean(r["diagnostics"]["ref_eig_chosen_nats_by_query"]) for r in recs)
        out["ref_p_best@10"] = _ms(r["diagnostics"]["ref_p_best_by_turn"][b] for r in recs)
        out["ref_p_best_by_turn"] = [float(np.mean([r["diagnostics"]["ref_p_best_by_turn"][t] for r in recs])) for t in range(b + 1)]
        out["ref_eig_optimal_by_query"] = [float(np.mean([r["diagnostics"]["ref_eig_optimal_by_query"][t] for r in recs])) for t in range(b)]
        out["ref_eig_regret_by_query"] = [float(np.mean([r["diagnostics"]["ref_eig_regret_nats_by_query"][t] for r in recs])) for t in range(b)]
    fq = Counter()
    for r in recs:
        i, j, _ = r["interactions"][0]
        fq[f"{min(i, j)}-{max(i, j)}"] += 1
    out["first_question_top5"] = fq.most_common(5)
    out["n_distinct_first_questions"] = len(fq)
    if recs and "turns" in recs[0]:
        out["final_parse_rate"] = _ms(r["final_parse_success"] for r in recs)
        out["in_legal_set_rate"] = _ms(t["in_legal_set"] for r in recs for t in r["turns"])
        out["mean_prompt_tokens_per_turn"] = _ms(t["prompt_tokens"] for r in recs for t in r["turns"])
        out["mean_new_tokens_per_turn"] = _ms(t["new_tokens"] for r in recs for t in r["turns"])
        out["mean_final_prompt_tokens"] = _ms(r["final_prompt_tokens"] for r in recs)
        out["distinct_pairs_per_episode"] = _ms(r["rates"]["distinct_pairs"] for r in recs)
    return out


def compute_summary(cfg: dict) -> dict:
    runs = {}
    for split in cfg["splits"]:
        p = os.path.join(reports_dir(cfg), f"run_meta_{split}.json")
        if os.path.exists(p):
            with open(p) as f:
                runs[split] = json.load(f)["runs"]
    wall = sum(r.get("wall_seconds", 0.0) or 0.0 for rs in runs.values() for r in rs)
    eps = sum(r.get("episodes_done_this_run", 0) or 0 for rs in runs.values() for r in rs)
    pt = sum(r.get("prompt_tokens_this_run", 0) or 0 for rs in runs.values() for r in rs)
    nt = sum(r.get("new_tokens_this_run", 0) or 0 for rs in runs.values() for r in rs)
    first = next((r for rs in runs.values() for r in rs), {})
    be = first.get("backend", {})
    return {"gpus": [g["name"] for g in first.get("gpus", [])], "n_gpus": len(first.get("gpus", [])),
            "precision": be.get("dtype"), "tensor_parallel_size": be.get("tensor_parallel_size"), "vllm_version": be.get("vllm_version"),
            "max_num_seqs": be.get("max_num_seqs"), "enable_prefix_caching": be.get("enable_prefix_caching"),
            "model_load_seconds": be.get("load_seconds"), "rollout_wall_seconds_all_runs": wall, "episodes_generated": eps,
            "total_generations": eps * (int(cfg["question_budget"]) + 1), "prompt_tokens": pt, "new_tokens": nt,
            "processed_tokens_per_second": ((pt + nt) / wall) if wall else None, "generated_tokens_per_second": (nt / wall) if wall else None,
            "episodes_per_hour": (3600.0 * eps / wall) if wall else None,
            "mean_generation_seconds_per_episode": (wall / eps) if eps else None,
            "slurm_job_ids": sorted({str(r.get("slurm_job_id")) for rs in runs.values() for r in rs}), "runs": runs}


def fmt(ms, nd=3):
    if ms is None or not isinstance(ms, dict) or ms.get("mean") is None:
        return "n/a"
    return f"{ms['mean']:.{nd}f} ± {ms['sem']:.{nd}f}"


def f1(x, nd=2):
    return "n/a" if x is None else f"{x:.{nd}f}"


def build_report(cfg: dict) -> dict:
    b = int(cfg["question_budget"])
    rep = {"generated_utc": utc_now(), "teacher": cfg["teacher_name"], "teacher_display": TEACHER_DISPLAY_NAME,
           "teacher_model": cfg["teacher_model"], "teacher_revision": cfg["teacher_revision"], "teacher_seed": cfg["teacher_seed"],
           "decoding": cfg["decoding"], "engine": cfg["engine"], "question_budget": b, "files": {}, "by_split": {},
           "reference": {}, "compute": compute_summary(cfg)}
    qc_path = os.path.join(reports_dir(cfg), "master_trace_70b_qc.json")
    rep["qc_status"] = json.load(open(qc_path))["status"] if os.path.exists(qc_path) else "not run"
    smoke = os.path.join(os.path.dirname(reports_dir(cfg)), "smoke", "smoke_report.json")
    rep["smoke"] = {k: v for k, v in json.load(open(smoke)).items() if k in ("status", "recommended_wave_size", "estimated_full_hours", "batch_invariance")} if os.path.exists(smoke) else None
    for split in cfg["splits"]:
        p = trace_file(cfg, split)
        if not os.path.exists(p):
            continue
        recs = read_jsonl(p)
        from common import sha256_file
        rep["files"][f"{split}/{cfg['teacher_name']}"] = {"path": os.path.abspath(p), "sha256": sha256_file(p), "records": len(recs)}
        rep["by_split"][split] = summarize(recs, b)
        rep["reference"][split] = {}
        for t in cfg.get("reference_teachers", [cfg["reference_teacher"]]):
            rp = reference_trace_file(cfg, split, t)
            if os.path.exists(rp):
                ref = read_jsonl(rp)
                if [r["episode_id"] for r in ref] == [r["episode_id"] for r in recs]:
                    rep["reference"][split][t] = summarize(ref, b)
                else:
                    rep["reference"][split][t] = {"error": "episode pairing differs", "episodes": len(ref)}
    return rep


def to_markdown(cfg: dict, rep: dict) -> str:
    c = rep["compute"]
    L = [f"# 70B teacher data report — {cfg['teacher_model']} (Movie Recommendation)", "",
         f"Generated {rep['generated_utc']}. QC status: **{rep['qc_status']}**.", "",
         "## Teacher condition", "", "```text",
         f"teacher model/revision = {cfg['teacher_model']} @ {cfg['teacher_revision']}",
         f"precision              = {c.get('precision')} (BF16, unquantized)   tensor parallel = {c.get('tensor_parallel_size')}   max_num_seqs = {c.get('max_num_seqs')}   prefix caching = {c.get('enable_prefix_caching')}",
         f"GPUs                   = {c.get('n_gpus')} x {c.get('gpus')[0] if c.get('gpus') else 'n/a'}   vLLM {c.get('vllm_version')}",
         f"decoding               = greedy (temperature 0, seed {cfg['decoding']['seed']}), question constraint = {cfg['decoding']['question_constraint']} "
         f"(not-yet-asked ordered pairs as full sentences), final constraint = {cfg['decoding']['final_constraint']} (40 unseen titles), engine = {cfg['engine'].get('constraint_engine')}",
         f"episodes generated     = {c.get('episodes_generated')} ({c.get('total_generations')} generations; {c.get('prompt_tokens')} prompt + {c.get('new_tokens')} new tokens)",
         f"rollout wall time      = {f1((c.get('rollout_wall_seconds_all_runs') or 0) / 3600)} h over Slurm jobs {c.get('slurm_job_ids')}",
         f"throughput             = {f1(c.get('episodes_per_hour'), 0)} episodes/hour, {f1(c.get('mean_generation_seconds_per_episode'), 1)} s/episode (amortised), "
         f"{f1(c.get('processed_tokens_per_second'), 0)} tok/s processed, {f1(c.get('generated_tokens_per_second'), 0)} tok/s generated",
         f"model load             = {f1(c.get('model_load_seconds'), 0)} s",
         f"smoke                  = {rep.get('smoke')}", "```", "",
         "## Synthetic teacher quality (same frozen episodes as the Bayesian teachers)", "",
         "`p_best@10` = reference-posterior (200k grid particles, tau 0.1) mass on the true best unseen movie after the 10 answers; "
         "`ref-EIG optimal` = fraction of questions attaining the maximal BALD-EIG under that posterior (ties counted).", "",
         "| split | teacher | N | Success@10 | top1 (Stage-1) | norm rank | norm regret | ref-EIG optimal | ref-EIG regret (nats) | p_best@10 | valid / repeat / no-pref | wall s/ep |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|"]
    for split, s in rep["by_split"].items():
        L.append(f"| {split} | {TEACHER_DISPLAY_NAME} | {s['episodes']} | {fmt(s['success@10'])} | {fmt(s['top1_stage1@10'])} | {fmt(s['norm_rank@10'])} | "
                 f"{fmt(s['norm_regret@10'])} | {fmt(s.get('ref_eig_optimal_rate'))} | {fmt(s.get('ref_eig_regret_nats'))} | {fmt(s.get('ref_p_best@10'))} | "
                 f"{f1(s['valid_question_rate']['mean'], 3)} / {f1(s['repeated_question_rate']['mean'], 3)} / {f1(s['no_preference_rate']['mean'], 3)} | {f1(s['wall_time_s']['mean'], 2)} |")
        for t, r in rep["reference"].get(split, {}).items():
            if "error" in r:
                L.append(f"| {split} | {TEACHER_DISPLAY.get(t, t)} (reference) | {r['episodes']} | pairing differs | | | | | | | | |")
                continue
            L.append(f"| {split} | {TEACHER_DISPLAY.get(t, t)} (reference) | {r['episodes']} | {fmt(r['success@10'])} | {fmt(r['top1_stage1@10'])} | {fmt(r['norm_rank@10'])} | "
                     f"{fmt(r['norm_regret@10'])} | {fmt(r.get('ref_eig_optimal_rate'))} | {fmt(r.get('ref_eig_regret_nats'))} | {fmt(r.get('ref_p_best@10'))} | "
                     f"{f1(r['valid_question_rate']['mean'], 3)} / {f1(r['repeated_question_rate']['mean'], 3)} / {f1(r['no_preference_rate']['mean'], 3)} | {f1(r['wall_time_s']['mean'], 2)} |")
    L += ["", "## Format / protocol", "", "```text"]
    for split, s in rep["by_split"].items():
        L.append(f"{split}: valid question rate {f1(s['valid_question_rate']['mean'], 3)}, repeated {f1(s['repeated_question_rate']['mean'], 3)}, "
                 f"in legal set {f1((s.get('in_legal_set_rate') or {}).get('mean'), 3)}, final parse {f1((s.get('final_parse_rate') or {}).get('mean'), 3)}, "
                 f"prompt tokens/turn {f1((s.get('mean_prompt_tokens_per_turn') or {}).get('mean'), 0)}, new tokens/turn {f1((s.get('mean_new_tokens_per_turn') or {}).get('mean'), 1)}, "
                 f"distinct pairs/episode {f1((s.get('distinct_pairs_per_episode') or {}).get('mean'), 2)}")
        L.append(f"{split}: first question top-5 {s['first_question_top5']} ({s['n_distinct_first_questions']} distinct)")
    L += ["```", ""]
    first = next(iter(rep["by_split"]), None)
    if first and "ref_p_best_by_turn" in rep["by_split"][first]:
        s = rep["by_split"][first]
        L += [f"## Per-turn reference-posterior curves ({first} split)", "", "```text",
              "70B  ref-EIG optimal (q=1..10): " + " ".join(f"{x:.2f}" for x in s["ref_eig_optimal_by_query"]),
              "70B  ref-EIG regret  (q=1..10): " + " ".join(f"{x:.2f}" for x in s["ref_eig_regret_by_query"]),
              "70B  p_best          (t=0..10): " + " ".join(f"{x:.2f}" for x in s["ref_p_best_by_turn"])]
        for t, r in rep["reference"].get(first, {}).items():
            if "ref_p_best_by_turn" in r:
                L.append(f"{TEACHER_DISPLAY.get(t, t):<20} p_best (t=0..10): " + " ".join(f"{x:.2f}" for x in r["ref_p_best_by_turn"]))
        L += ["```", ""]
    L += ["Synthetic-bank numbers are not expected to equal official-row numbers.  The LLM teacher emits one recommendation, so only "
          "single-recommendation metrics apply (D10); its question validity is 1.000 by construction (legal-string constraint), so the "
          "comparison with the Bayesian teachers is about decision quality, not formatting.", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--doc", default=os.path.join(HERE, "docs", "stage2_movie_70b_teacher_data_report.md"))
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    rep = build_report(cfg)
    if not rep["by_split"]:
        print("no 70B trace files found -- nothing to report")
        return 2
    write_json(os.path.join(reports_dir(cfg), "master_trace_70b_report.json"), rep)
    md = to_markdown(cfg, rep)
    with open(os.path.join(reports_dir(cfg), "master_trace_70b_report.md"), "w") as f:
        f.write(md)
    os.makedirs(os.path.dirname(args.doc), exist_ok=True)
    with open(args.doc, "w") as f:
        f.write(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
