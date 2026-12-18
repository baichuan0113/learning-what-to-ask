"""Teacher-quality + compute report for the 70B Master Traces (plan sections 14, 15, 32, 40).

    python teacher_70b/report_70b_teacher.py --config teacher_70b/configs/llama31_70b_instruct_teacher.yaml

Writes <traces_dir>/reports/master_trace_70b_report.{json,md} and
teacher_70b/docs/stage2_circuit_70b_teacher_data_report.md.  Metrics (overall
and per inventory, per split): Success@18, Bit Accuracy@18, exact-EIG optimal
rate, mean/median EIG regret, mean selected EIG, identification rate of the
exact posterior after 12 / 18 queries (the LLM teacher emits one final guess,
so "Success@12" is reported as this post-hoc identification proxy), per-turn
curves, and the same numbers for the ELBO+EIG teacher on the same episodes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from common import (INVENTORIES, inventory_label, load_config, reference_trace_file, reports_dir, resolve,  # noqa: E402
                    trace_file, utc_now)
from master_trace_schema import read_jsonl, write_json  # noqa: E402


def _m(xs):
    xs = list(xs)
    return float(np.mean(xs)) if xs else float("nan")


def agg_70b(recs: List[dict], b: int = 18) -> dict:
    reg = [t["eig_regret"] for r in recs for t in r["turns"]]
    return {"n": len(recs),
            "success_at_18": _m(r["success_at_18"] for r in recs),
            "bit_accuracy_at_18": _m(r["bit_accuracy_at_18"] for r in recs),
            "final_parse_rate": _m(r["final_parse_success"] for r in recs),
            "valid_query_rate": _m(t["valid"] and not t["repeated"] for r in recs for t in r["turns"]),
            "invalid_query_rate": _m(not t["valid"] for r in recs for t in r["turns"]),
            "repeated_query_rate": _m(t["valid"] and t["repeated"] for r in recs for t in r["turns"]),
            "eig_optimal_rate": _m(t["eig_optimal"] for r in recs for t in r["turns"]),
            "mean_eig_regret": _m(reg), "median_eig_regret": float(np.median(reg)) if reg else float("nan"),
            "mean_selected_eig": _m(t["exact_selected_eig"] for r in recs for t in r["turns"]),
            "identified_at_12_rate": _m(r["identified_at_12"] for r in recs),
            "identified_at_18_rate": _m(r["identified_at_18"] for r in recs),
            "eig_optimal_rate_by_turn": [_m(r["turns"][t]["eig_optimal"] for r in recs) for t in range(b)],
            "eig_regret_by_turn": [_m(r["turns"][t]["eig_regret"] for r in recs) for t in range(b)],
            "mean_generation_seconds_per_episode": _m(r["total_generation_seconds"] for r in recs),
            "mean_prompt_tokens_per_turn": _m(t["prompt_tokens"] for r in recs for t in r["turns"]),
            "mean_new_tokens_per_turn": _m(t["new_tokens"] for r in recs for t in r["turns"])}


def agg_ref(recs: List[dict], b: int = 18) -> dict:
    """Same quantities for a Bayesian (ELBO+EIG) trace on the same episodes."""
    reg = [x for r in recs for x in r["exact_eig_regret_bits_by_query"][:b]]
    return {"n": len(recs),
            "success_at_12": _m(r["success_by_turn"][12] for r in recs),
            "success_at_18": _m(r["success_at_18"] for r in recs),
            "bit_accuracy_at_18": _m(r["bit_accuracy_at_18"] for r in recs),
            "eig_optimal_rate": _m(x <= 1e-9 for x in reg),
            "mean_eig_regret": _m(reg), "median_eig_regret": float(np.median(reg)) if reg else float("nan"),
            "mean_selected_eig": _m(x for r in recs for x in r["exact_eig_chosen_bits_by_query"][:b]),
            "identified_at_12_rate": _m(r["n_consistent_by_turn"][12] == 1 for r in recs),
            "identified_at_18_rate": _m(r["n_consistent_by_turn"][18] == 1 for r in recs),
            "eig_regret_by_turn": [_m(r["exact_eig_regret_bits_by_query"][t] for r in recs) for t in range(b)],
            "mean_wall_time_s": _m(r["wall_time_s"] for r in recs)}


def by_inventory(recs, fn):
    out = {"overall": fn(recs)}
    for inv in INVENTORIES:
        sub = [r for r in recs if inventory_label(r["inventory"]) == inv]
        if sub:
            out[inv] = fn(sub)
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
    gens = eps * (int(cfg["query_budget"]) + 1)
    first = next((r for rs in runs.values() for r in rs), {})
    be = first.get("backend", {})
    return {"gpus": [g["name"] for g in first.get("gpus", [])], "n_gpus": len(first.get("gpus", [])),
            "precision": be.get("dtype"), "tensor_parallel_size": be.get("tensor_parallel_size"),
            "vllm_version": be.get("vllm_version"), "model_load_seconds": be.get("load_seconds"),
            "rollout_wall_seconds_all_runs": wall, "episodes_generated": eps, "total_generations": gens,
            "episodes_per_hour": (3600.0 * eps / wall) if wall else None,
            "mean_generation_seconds_per_episode": (wall / eps) if eps else None,
            "slurm_job_ids": sorted({str(r.get("slurm_job_id")) for rs in runs.values() for r in rs}),
            "runs": runs}


def fmt(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    b = int(cfg["query_budget"])
    rep = {"generated_utc": utc_now(), "teacher_model": cfg["teacher_model"], "teacher_revision": cfg["teacher_revision"],
           "teacher_seed": cfg["teacher_seed"], "decoding": cfg["decoding"], "engine": cfg["engine"],
           "splits": {}, "reference_teacher": cfg["reference_teacher"], "reference": {}, "compute": compute_summary(cfg)}
    qc_path = os.path.join(reports_dir(cfg), "master_trace_70b_qc.json")
    rep["qc_status"] = json.load(open(qc_path))["status"] if os.path.exists(qc_path) else "not run"
    for split in cfg["splits"]:
        recs = read_jsonl(trace_file(cfg, split))
        rep["splits"][split] = by_inventory(recs, lambda x: agg_70b(x, b))
        ref = read_jsonl(reference_trace_file(cfg, split))
        assert [r["episode_id"] for r in ref] == [r["episode_id"] for r in recs], "reference pairing broken"
        rep["reference"][split] = by_inventory(ref, lambda x: agg_ref(x, b))
    write_json(os.path.join(reports_dir(cfg), "master_trace_70b_report.json"), rep)
    c = rep["compute"]
    L = [f"# 70B teacher data report — {cfg['teacher_model']}", "", f"Generated {rep['generated_utc']}. QC status: **{rep['qc_status']}**.", "",
         "## Teacher condition", "", "```text",
         f"teacher model/revision = {cfg['teacher_model']} @ {cfg['teacher_revision']}",
         f"precision              = {c.get('precision')} (BF16, unquantized)   tensor parallel = {c.get('tensor_parallel_size')}",
         f"GPUs                   = {c.get('n_gpus')} x {c.get('gpus')[0] if c.get('gpus') else 'n/a'}   vLLM {c.get('vllm_version')}",
         f"decoding               = greedy (temperature 0, seed {cfg['decoding']['seed']}), query constraint = {cfg['decoding']['query_constraint']}, "
         f"final constraint = {cfg['decoding']['final_constraint']}",
         f"episodes generated     = {c.get('episodes_generated')} ({c.get('total_generations')} generations)",
         f"rollout wall time      = {fmt((c.get('rollout_wall_seconds_all_runs') or 0) / 3600, 2)} h over Slurm jobs {c.get('slurm_job_ids')}",
         f"throughput             = {fmt(c.get('episodes_per_hour'), 0)} episodes/hour, {fmt(c.get('mean_generation_seconds_per_episode'), 1)} s/episode (amortised)",
         f"model load             = {fmt(c.get('model_load_seconds'), 0)} s", "```", "",
         "## Synthetic teacher quality (same frozen episodes as ELBO+EIG)", "",
         "`Ident@12/@18` = exact posterior identified the hidden table after 12 / 18 queries (post-hoc proxy for Success@12; "
         "the LLM teacher emits a single final guess at 18).", "",
         "| split | inventory | N | teacher | Success@18 | Bit Acc | Ident@12 | Ident@18 | EIG optimal | mean regret | median regret | sel. EIG |",
         "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for split in cfg["splits"]:
        for inv in ["overall"] + INVENTORIES:
            a = rep["splits"][split].get(inv)
            r = rep["reference"][split].get(inv)
            if a:
                L.append(f"| {split} | {inv} | {a['n']} | Llama-3.1-70B-Instruct | {fmt(a['success_at_18'])} | {fmt(a['bit_accuracy_at_18'])} | "
                         f"{fmt(a['identified_at_12_rate'])} | {fmt(a['identified_at_18_rate'])} | {fmt(a['eig_optimal_rate'])} | "
                         f"{fmt(a['mean_eig_regret'])} | {fmt(a['median_eig_regret'])} | {fmt(a['mean_selected_eig'])} |")
            if r:
                L.append(f"| {split} | {inv} | {r['n']} | ELBO+EIG (reference) | {fmt(r['success_at_18'])} | {fmt(r['bit_accuracy_at_18'])} | "
                         f"{fmt(r['identified_at_12_rate'])} | {fmt(r['identified_at_18_rate'])} | {fmt(r['eig_optimal_rate'])} | "
                         f"{fmt(r['mean_eig_regret'])} | {fmt(r['median_eig_regret'])} | {fmt(r['mean_selected_eig'])} |")
    L += ["", "## Format / protocol", "", "```text"]
    for split in cfg["splits"]:
        a = rep["splits"][split]["overall"]
        L.append(f"{split}: valid query rate {fmt(a['valid_query_rate'])}, invalid {fmt(a['invalid_query_rate'])}, repeated {fmt(a['repeated_query_rate'])}, "
                 f"final parse {fmt(a['final_parse_rate'])}, prompt tokens/turn {fmt(a['mean_prompt_tokens_per_turn'], 0)}, new tokens/turn {fmt(a['mean_new_tokens_per_turn'], 1)}")
    L += ["```", "", "## Per-turn exact-EIG curves (t = 1..18, train split)", "", "```text"]
    a = rep["splits"][cfg["splits"][0]]["overall"]
    r = rep["reference"][cfg["splits"][0]]["overall"]
    L += [f"70B  EIG-optimal rate: " + " ".join(f"{x:.2f}" for x in a["eig_optimal_rate_by_turn"]),
          f"70B  EIG regret:       " + " ".join(f"{x:.2f}" for x in a["eig_regret_by_turn"]),
          f"ELBO EIG regret:       " + " ".join(f"{x:.2f}" for x in r["eig_regret_by_turn"]), "```", ""]
    md = "\n".join(L)
    with open(os.path.join(reports_dir(cfg), "master_trace_70b_report.md"), "w") as f:
        f.write(md)
    doc = os.path.join(HERE, "docs", "stage2_circuit_70b_teacher_data_report.md")
    os.makedirs(os.path.dirname(doc), exist_ok=True)
    with open(doc, "w") as f:
        f.write(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
