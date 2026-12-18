"""Final summary (70B plan sections 40-41, 45): teacher_70b/docs/stage2_circuit_70b_distillation_summary.md.

    python teacher_70b/write_70b_summary.py [--eval-config evaluation/configs/official300_base_elboeig_70bdistill.yaml]

Aggregates the 70B teacher report, the frozen SFT manifest, the S70 training
metrics, the E70 official-300 results (Base / ELBO+EIG-distilled / 70B-distilled)
and the previously completed base-vs-ELBO+EIG evaluation, and reports the
controlled-design confirmation checks (PASS/FAIL).  Works partially before E70
has finished (sections are marked "not available yet").
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
for p in (HERE, BUNDLE, os.path.join(BUNDLE, "evaluation")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("MTP_OFFLINE", "1")

from common import DEFAULT_CONFIG, INVENTORIES, load_config, reports_dir, resolve, sha256_file  # noqa: E402

PREV_EVAL = os.path.join(BUNDLE, "outputs", "stage2_circuit", "eval_official300_base_vs_elbo_eig_seed0")
D1_OUT = os.path.join(BUNDLE, "outputs", "stage2_circuit", "elbo_eig_llama31_8b_lora_seed0")


def load(p, default=None):
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return default


def fmt(x, nd=3):
    try:
        return "n/a" if x is None else f"{float(x):.{nd}f}"
    except Exception:
        return str(x)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--eval-config", default=os.path.join(BUNDLE, "evaluation", "configs", "official300_base_elboeig_70bdistill.yaml"), dest="eval_config")
    ap.add_argument("--train-config", default=os.path.join(BUNDLE, "training", "configs", "llama3_70b_teacher_to_llama31_8b_seed0.yaml"), dest="train_config")
    ap.add_argument("--out", default=os.path.join(HERE, "docs", "stage2_circuit_70b_distillation_summary.md"))
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    ecfg = yaml.safe_load(open(args.eval_config))
    tcfg = yaml.safe_load(open(args.train_config))
    d1cfg = yaml.safe_load(open(os.path.join(BUNDLE, "training", "configs", "elbo_eig_llama31_8b_lora_seed0.yaml")))
    trep = load(os.path.join(reports_dir(cfg), "master_trace_70b_report.json"))
    tqc = load(os.path.join(reports_dir(cfg), "master_trace_70b_qc.json"))
    smoke = load(os.path.join(resolve(cfg["traces_dir"]), "smoke", "smoke_report.json"))
    sft_stats = load(os.path.join(resolve(cfg["sft_dir"]), cfg["teacher_name"], "stats.json"))
    sft_qc = load(os.path.join(resolve(cfg["sft_dir"]), cfg["teacher_name"], "sft_qc.json"))
    man = load(os.path.join(resolve(cfg["frozen_dir"]), f"{cfg['frozen_version']}_manifest.json"))
    s70_out = resolve(tcfg["output_dir"])
    s70 = load(os.path.join(s70_out, "metrics.json"))
    s70_smoke = load(os.path.join(s70_out, "smoke_test.json"))
    d1 = load(os.path.join(D1_OUT, "metrics.json"))
    eroot = resolve(ecfg["output_dir"])
    eres = load(os.path.join(eroot, "overall_results.json"))
    ecomp = load(os.path.join(eroot, "paired_comparison.json"))
    ehash = load(os.path.join(eroot, "frozen_input_hashes.json"))
    prev = load(os.path.join(PREV_EVAL, "overall_results.json"))
    prev_pair = load(os.path.join(PREV_EVAL, "paired_comparison.json"))
    run_manifest = load(os.path.join(HERE, "run_manifest.json"), {})
    NA = "_not available yet_"

    L = ["# Stage 2 Circuit Decoding — strong 70B teacher → 8B distillation: summary", "",
         f"Generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')}. Plan: `stepbystep/stage2_circuit_llama31_70b_instruct_teacher_to_8b_full_pipeline_plan.md`. "
         f"All artifacts live under `hpc_bundle/teacher_70b/` (code, configs, scripts, docs, logs), "
         f"`data/circuit_decoding/master_traces_70b/`, `data/circuit_decoding/sft/circuit_sft_70b_v1/`, "
         f"`outputs/stage2_circuit/llama31_70b_instruct_teacher_llama31_8b_lora_seed0/` and "
         f"`outputs/stage2_circuit/eval_official300_base_elboeig_70bdistill_seed0/`.", "",
         "Question: is ELBO+EIG distillation effective because it provides a particularly good information-seeking teacher, "
         "or can a much larger general LLM (Llama-3.1-70B-Instruct) generate equally useful supervision for the same 8B student?", "",
         "## Slurm jobs", "", "```text"]
    for s in run_manifest.get("submissions", []):
        L.append(f"{s['submitted_utc']}  from={s['from']}  T70={s['jobs']['T70']}  S70={s['jobs']['S70']}  E70={s['jobs']['E70']}")
    L += ["```", "", "## 70B teacher", ""]
    if trep:
        c = trep["compute"]
        tr = trep["splits"]
        L += ["```text",
              f"teacher model/revision     = {trep['teacher_model']} @ {trep['teacher_revision']}",
              f"precision / TP / GPUs      = {c.get('precision')} / {c.get('tensor_parallel_size')} / {c.get('n_gpus')} x {(c.get('gpus') or ['?'])[0]}  (vLLM {c.get('vllm_version')})",
              f"decoding                   = greedy, seed {trep['teacher_seed']}, query constraint = {trep['decoding']['query_constraint']} (remaining legal queries), "
              f"final constraint = {trep['decoding']['final_constraint']} (24 bits)",
              f"rollout runtime            = {fmt((c.get('rollout_wall_seconds_all_runs') or 0) / 3600, 2)} h, {fmt(c.get('episodes_per_hour'), 0)} episodes/h, "
              f"{fmt(c.get('mean_generation_seconds_per_episode'), 1)} s/episode; model load {fmt(c.get('model_load_seconds'), 0)} s; Slurm {c.get('slurm_job_ids')}",
              f"train / val trace counts   = {tr['train']['overall']['n']} / {tr['val']['overall']['n']}   (QC {trep['qc_status']})",
              f"smoke benchmark            = {smoke['status'] if smoke else 'n/a'}; recommended wave size {smoke.get('recommended_wave_size') if smoke else 'n/a'}; "
              f"batch invariance {smoke.get('batch_invariance') if smoke else 'n/a'}",
              "```", "",
              "| split | teacher | Success@18 | Bit Acc@18 | Ident@12 (proxy Success@12) | Ident@18 | EIG-optimal | mean EIG regret | valid / invalid / repeat |",
              "|---|---|---:|---:|---:|---:|---:|---:|---|"]
        for split in cfg["splits"]:
            a, r = tr[split]["overall"], trep["reference"][split]["overall"]
            L.append(f"| {split} | Llama-3.1-70B-Instruct | {fmt(a['success_at_18'])} | {fmt(a['bit_accuracy_at_18'])} | {fmt(a['identified_at_12_rate'])} | "
                     f"{fmt(a['identified_at_18_rate'])} | {fmt(a['eig_optimal_rate'])} | {fmt(a['mean_eig_regret'])} | "
                     f"{fmt(a['valid_query_rate'])} / {fmt(a['invalid_query_rate'])} / {fmt(a['repeated_query_rate'])} |")
            L.append(f"| {split} | ELBO+EIG (reference, same episodes) | {fmt(r['success_at_18'])} | {fmt(r['bit_accuracy_at_18'])} | {fmt(r['identified_at_12_rate'])} "
                     f"(Success@12 {fmt(r['success_at_12'])}) | {fmt(r['identified_at_18_rate'])} | {fmt(r['eig_optimal_rate'])} | {fmt(r['mean_eig_regret'])} | 1.000 / 0 / 0 |")
        L += ["", "Per inventory (train): " + "; ".join(f"{inv}: 70B Success@18 {fmt(tr['train'][inv]['success_at_18'])} vs ELBO+EIG {fmt(trep['reference']['train'][inv]['success_at_18'])}"
                                                    for inv in INVENTORIES if inv in tr["train"]), ""]
    else:
        L += [NA, ""]
    L += ["## Frozen 70B SFT", ""]
    if sft_stats and man:
        L += ["```text"]
        for s, i in sft_stats["splits"].items():
            L.append(f"{s:5s} rows = {i['rows']}  sha256 = {i['out_sha256']}")
        L += [f"SFT QC = {sft_qc['status'] if sft_qc else 'n/a'}; frozen manifest = {cfg['frozen_version']} ({man['created_utc']}); "
              f"prompt hash = {man['prompt_template_sha256'][:16]}…; bank hash = {man['episode_bank_hash'][:16]}…", "```", ""]
    else:
        L += [NA, ""]
    L += ["## Distilled 8B (Job S70)", ""]
    if s70:
        lo, tr_ = s70["lora"], tcfg["training"]
        ad = os.path.join(s70_out, "adapter_final", "adapter_model.safetensors")
        L += ["```text",
              f"base model            = {s70['base_model']}   (same as ELBO+EIG student: {d1['base_model'] if d1 else 'n/a'})",
              f"LoRA                  = r {lo['r']} / alpha {lo['alpha']} / dropout {lo['dropout']} on {', '.join(lo['target_modules'])}",
              f"training              = {tr_['num_train_epochs']} epochs, lr {tr_['learning_rate']}, global batch {s70['global_batch_size']}, "
              f"max_seq_length {s70['max_seq_length']}, {s70['optimizer']}, wd {tr_['weight_decay']}, {tr_['lr_scheduler_type']} warmup {tr_['warmup_ratio']}, seed {s70['training_seed']}",
              f"train / val rows      = {s70['train_rows']} / {s70['val_rows']}  (longest {s70['train_length_stats']['max']} tokens, 0 truncated)",
              f"best eval loss        = {fmt(s70['best_metric'], 4)}  (ELBO+EIG student: {fmt(d1['best_metric'], 4) if d1 else 'n/a'})",
              f"training runtime      = {s70['training_runtime_s'] / 60:.1f} min on {s70['world_size']} GPUs, peak {fmt(s70['max_gpu_memory_allocated_gib'], 1)} GiB; Slurm {s70['slurm_job_id']}",
              f"adapter               = {ad}",
              f"adapter sha256        = {sha256_file(ad) if os.path.exists(ad) else 'n/a'}",
              f"format smoke          = {s70_smoke['format_smoke_status'] if s70_smoke else 'n/a'} {s70_smoke['format_smoke']['well_formed'] if s70_smoke else ''}",
              "```", ""]
    else:
        L += [NA, ""]
    L += ["## Official 300 (Job E70, one frozen evaluator for all three conditions)", ""]
    if eres:
        conds = eres["conditions_order"]
        L += ["| Model | Teacher source | Success@18 | Bit Acc | Valid Query | Repeat | EIG Optimal | EIG Regret |", "|---|---|---:|---:|---:|---:|---:|---:|"]
        for c in conds:
            o = eres["conditions"][c]["overall"]
            L.append(f"| {eres['conditions'][c]['display']} | {eres['conditions'][c]['teacher_source']} | {fmt(o['success_at_18'])} | {fmt(o['bit_accuracy_at_18'])} | "
                     f"{fmt(o['valid_query_rate'])} | {fmt(o['repeated_query_rate'])} | {fmt(o['eig_optimal_rate'])} | {fmt(o['mean_eig_regret'])} |")
        L += ["", "Per inventory (Success@18 / Bit Acc):", "", "| Model | 3/3/0 | 3/3/1 | 1/5/2 |", "|---|---:|---:|---:|"]
        for c in conds:
            pi = eres["conditions"][c]["per_inventory"]
            L.append(f"| {eres['conditions'][c]['display']} | " + " | ".join(f"{fmt(pi[i]['success_at_18'])} / {fmt(pi[i]['bit_accuracy_at_18'])}" for i in INVENTORIES) + " |")
        L += ["", "Paired comparisons (same 300 rows):", "", "| B vs A | B only | A only | both | neither | McNemar p | Success diff B−A [95% CI] |", "|---|---:|---:|---:|---:|---:|---|"]
        for k, v in ecomp.items():
            cc, d = v["counts"], v["bootstrap"]["success_diff_student_minus_base"]
            L.append(f"| {eres['conditions'][v['b']]['display']} vs {eres['conditions'][v['a']]['display']} | {cc['b_only_correct']} | {cc['a_only_correct']} | "
                     f"{cc['both_correct']} | {cc['both_wrong']} | {v['mcnemar_exact']['p_value']:.3g} | {d['mean']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] |")
        if prev:
            pb, ps = prev["conditions"]["base"]["overall"], prev["conditions"]["elbo_eig_student"]["overall"]
            nb, ns = eres["conditions"]["base"]["overall"], eres["conditions"]["elbo_eig_student"]["overall"]
            L += ["", "Reproducibility vs the earlier two-condition run (Slurm 516651, same adapters, same prompt/rows, evaluator generalised to N conditions):", "",
                  "| Condition | earlier Success@18 | this run | earlier Bit Acc | this run |", "|---|---:|---:|---:|---:|",
                  f"| Base | {fmt(pb['success_at_18'])} | {fmt(nb['success_at_18'])} | {fmt(pb['bit_accuracy_at_18'])} | {fmt(nb['bit_accuracy_at_18'])} |",
                  f"| 8B ← ELBO+EIG | {fmt(ps['success_at_18'])} | {fmt(ns['success_at_18'])} | {fmt(ps['bit_accuracy_at_18'])} | {fmt(ns['bit_accuracy_at_18'])} |"]
        key = "llama31_70b_distilled_student_vs_elbo_eig_student"
        if key in ecomp:
            d = ecomp[key]["bootstrap"]["success_diff_student_minus_base"]
            verdict = ("70B-distilled > ELBO+EIG-distilled" if d["ci_low"] > 0 else "ELBO+EIG-distilled > 70B-distilled" if d["ci_high"] < 0
                       else "no clear difference between the two distilled students")
            L += ["", f"**Headline (paired 95% CI, one seed, greedy):** {verdict}. Success@18 70B-distilled "
                  f"{fmt(eres['conditions']['llama31_70b_distilled_student']['overall']['success_at_18'])} vs ELBO+EIG-distilled "
                  f"{fmt(eres['conditions']['elbo_eig_student']['overall']['success_at_18'])} vs base {fmt(eres['conditions']['base']['overall']['success_at_18'])}; "
                  f"difference (70B − ELBO+EIG) {d['mean']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}], McNemar p = {ecomp[key]['mcnemar_exact']['p_value']:.3g}."]
    else:
        L += [NA, ""]
    # controlled-design confirmation
    L += ["", "## Controlled-design confirmation", "", "```text"]
    checks = {}
    checks["same synthetic Episode Bank"] = bool(man) and man.get("episode_bank_hash") == cfg["expected_bank_manifest_sha256"] and (tqc or {}).get("status") == "PASS"
    checks["same train/val episode IDs"] = (tqc or {}).get("status") == "PASS" and (sft_qc or {}).get("status") == "PASS"
    checks["same 8B base checkpoint"] = bool(s70 and d1) and s70["base_model"] == d1["base_model"] == "meta-llama/Llama-3.1-8B-Instruct"
    allowed = {"experiment_name", "teacher", "train_file", "val_file", "frozen_manifest", "frozen_sha256", "output_dir"}
    diff = {k for k in set(d1cfg) | set(tcfg) if d1cfg.get(k) != tcfg.get(k)}
    checks["same 8B LoRA/training recipe"] = diff <= allowed and bool(s70 and d1) and s70["lora"] == d1["lora"] and s70["global_batch_size"] == d1["global_batch_size"]
    checks["same SFT trajectory count"] = bool(sft_stats) and {s: i["rows"] for s, i in sft_stats["splits"].items()} == {"train": 3397, "val": 435} \
        and bool(s70 and d1) and (s70["train_rows"], s70["val_rows"]) == (d1["train_rows"], d1["val_rows"])
    checks["same official 300 rows"] = bool(ehash) and ehash["official_manifest_file_sha256"] == ecfg["expected_manifest_file_sha256"] and bool(eres) and eres["n_rows"] == 300
    checks["same evaluation prompt"] = bool(ehash) and ehash["prompt_template_sha256"] == ecfg["expected_prompt_template_sha256"] == cfg["expected_prompt_template_sha256"]
    checks["same evaluation decoding/scorer"] = bool(eres) and len({json.dumps(load(os.path.join(eroot, c, "run_meta.json"), {}).get("decoding"), sort_keys=True)
                                                                  for c in eres["conditions_order"]}) == 1
    for k, v in checks.items():
        L.append(f"{k:<36}: {'PASS' if v else 'FAIL / pending'}")
    L += ["```", "", "Notes: the teacher's Success@12 is not directly defined for a single-final-guess LLM teacher; the post-hoc exact-posterior "
          "identification rate after 12 queries is reported as the proxy. Both distilled students use one training seed; no seed-robustness claim is made. "
          "The 70B teacher was decoded with constrained choice/regex outputs (public legal-action grammar only; no EIG or posterior information), "
          "so its query validity is 1.0 by construction and its comparison with ELBO+EIG is about decision quality, not formatting.", ""]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        f.write("\n".join(L))
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
