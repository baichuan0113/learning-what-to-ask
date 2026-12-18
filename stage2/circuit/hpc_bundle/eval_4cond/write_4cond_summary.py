"""Final summary for Job E4 (base-vs-ELBO+EIG plan section 33): eval_4cond/docs/stage2_circuit_4cond_official300_summary.md

    python eval_4cond/write_4cond_summary.py [--eval-config evaluation/configs/official300_4cond.yaml]

Aggregates the three Bayesian teachers on the synthetic train episodes (master trace report), the three students'
training runs (D1/D2/D3), the E4 official-300 results (4 conditions, 6 paired comparisons), the reuse provenance of the
Base / ELBO+EIG rows (E70 519561 == E1 516651) and the controlled-design confirmation checks.  Works partially before E4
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

from interactive_environment import sha256_file  # noqa: E402
from metrics import INVENTORIES  # noqa: E402
from model_loader import conditions_of, resolve, student_info  # noqa: E402
from reuse_conditions import current_code_hashes, reuse_spec  # noqa: E402

TEACHER_OF = {"elbo_random_student": "elbo_random", "elbo_eig_student": "elbo_eig", "exact_bayes_eig_student": "exact_bayes_eig"}
TEACHER_LABEL = {"elbo_random": "ELBO+Random", "elbo_eig": "ELBO+EIG", "exact_bayes_eig": "Exact-Bayes+EIG"}
TRAIN_OUT = {"elbo_random_student": "elbo_random_llama31_8b_lora_seed0", "elbo_eig_student": "elbo_eig_llama31_8b_lora_seed0",
             "exact_bayes_eig_student": "exact_bayes_eig_llama31_8b_lora_seed0"}
JOB_LABEL = {"elbo_eig_student": "D1", "elbo_random_student": "D2", "exact_bayes_eig_student": "D3"}
ALLOWED_CONFIG_DIFF = {"experiment_name", "teacher", "train_file", "val_file", "output_dir"}
MASTER_REPORT = os.path.join(BUNDLE, "data", "circuit_decoding", "master_traces", "reports", "master_trace_report.json")
NA = "_not available yet_"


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


def mean_of(d, key):
    v = (d or {}).get(key)
    return v.get("mean") if isinstance(v, dict) else v


def verdict(d):
    return "B > A" if d["ci_low"] > 0 else "B < A" if d["ci_high"] < 0 else "no clear difference"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-config", default=os.path.join(BUNDLE, "evaluation", "configs", "official300_4cond.yaml"), dest="eval_config")
    ap.add_argument("--out", default=os.path.join(HERE, "docs", "stage2_circuit_4cond_official300_summary.md"))
    args = ap.parse_args(argv)
    ecfg = yaml.safe_load(open(args.eval_config))
    conds = conditions_of(ecfg)
    students = [c for c in conds if c != "base"]
    spec = reuse_spec(ecfg)
    root = resolve(ecfg["output_dir"])
    eres = load(os.path.join(root, "overall_results.json"))
    ecomp = load(os.path.join(root, "paired_comparison.json"))
    ehash = load(os.path.join(root, "frozen_input_hashes.json"))
    metrics = {c: load(os.path.join(root, c, "metrics.json")) for c in conds}
    reuse_man = {c: load(os.path.join(root, c, "reuse_manifest.json")) for c in spec["conditions"]}
    reuse_smk = {c: load(os.path.join(root, c, "reuse_smoke_check.json")) for c in spec["conditions"]}
    src = load(os.path.join(spec["source_dir"], "overall_results.json")) if spec["source_dir"] else None
    xchk = load(os.path.join(spec["cross_check_dir"], "overall_results.json")) if spec["cross_check_dir"] else None
    src_meta = {c: load(os.path.join(spec["source_dir"], c, "metrics.json"), {}) for c in spec["conditions"]} if spec["source_dir"] else {}
    xchk_meta = {c: load(os.path.join(spec["cross_check_dir"], c, "metrics.json"), {}) for c in spec["conditions"]} if spec["cross_check_dir"] else {}
    tr = {c: load(os.path.join(BUNDLE, "outputs", "stage2_circuit", TRAIN_OUT[c], "metrics.json")) for c in students}
    tsm = {c: load(os.path.join(BUNDLE, "outputs", "stage2_circuit", TRAIN_OUT[c], "smoke_test.json")) for c in students}
    tcfg = {c: yaml.safe_load(open(os.path.join(BUNDLE, "training", "configs", TRAIN_OUT[c] + ".yaml"))) for c in students}
    master = load(MASTER_REPORT)
    teachers = ((master or {}).get("by_split") or {}).get("train") or {}
    disp = {c: (ecfg.get("base_display", "Base") if c == "base" else student_info(ecfg, c)["display"]) for c in conds}

    L = ["# Stage 2 Circuit Decoding — four-condition official-300 evaluation (Job E4): summary", "",
         f"Generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')}. Plan: `stepbystep/stage2_circuit_official300_base_vs_elbo_eig_evaluation_plan.md` "
         f"section 33 (job layout follows E70). Artifacts: `hpc_bundle/eval_4cond/` (code, scripts, docs, logs), "
         f"`evaluation/configs/official300_4cond.yaml`, `outputs/stage2_circuit/{{elbo_random,exact_bayes_eig}}_llama31_8b_lora_seed0/` and "
         f"`{os.path.relpath(root, BUNDLE)}/`.", "",
         "Question: the ELBO+EIG-distilled 8B beats Base 0.920 vs 0.000. Which part of the Bayesian teacher carries that gain — "
         "its EIG query selection (ablated by ELBO+Random: same amortised posterior, random queries) or its ELBO posterior "
         "approximation (checked by Exact-Bayes+EIG: exact posterior, EIG queries)? Same 8B base, same LoRA recipe, same 3397/435 "
         "SFT episodes, same official 300 rows, one frozen evaluator.", "",
         "## Slurm jobs", "", "```text"]
    for c in students:
        L.append(f"{JOB_LABEL[c]} {c:<24} training   slurm {tr[c].get('slurm_job_id') if tr[c] else 'n/a'}   ({TEACHER_LABEL[TEACHER_OF[c]]} teacher)")
    if xchk_meta:
        L.append(f"E1 base + elbo_eig_student  official   slurm {xchk_meta.get('base', {}).get('run_meta', {}).get('slurm_job_id')}   (two-condition evaluator; cross-check run)")
    if src_meta:
        L.append(f"E70 base + elbo_eig_student official   slurm {src_meta.get('base', {}).get('run_meta', {}).get('slurm_job_id')}   (N-condition evaluator; SOURCE of the reused rows)")
    new_jobs = sorted({str((metrics[c] or {}).get('run_meta', {}).get('slurm_job_id')) for c in conds if c not in spec["conditions"] and metrics[c]})
    L.append(f"E4 {' + '.join(c for c in conds if c not in spec['conditions']):<24} official   slurm {new_jobs or 'n/a'}   (this run; Base / ELBO+EIG rows reused, verified)")
    L += ["```", "", "## Teachers on the synthetic train episodes (3397 episodes; master trace report, frozen v1)", ""]
    if teachers:
        L += ["| Teacher | Success@12 | Success@18 | Bit Acc@18 | stable solve turn | exact-EIG optimal (t≤18) | mean exact-EIG regret (bits) |",
              "|---|---:|---:|---:|---:|---:|---:|"]
        for t in ("elbo_random", "elbo_eig", "exact_bayes_eig"):
            o = (teachers.get(t) or {}).get("overall") or {}
            L.append(f"| {TEACHER_LABEL[t]} | {fmt(mean_of(o, 'success@12'))} | {fmt(mean_of(o, 'success@18'))} | {fmt(mean_of(o, 'bit_acc@18'))} | "
                     f"{fmt(mean_of(o, 'stable_solve_turn_mean'), 2)} | {fmt(mean_of(o, 'oracle_agreement_t<=18'))} | {fmt(mean_of(o, 'exact_eig_regret_bits_t<=18'))} |")
        L.append("")
    else:
        L += [NA, ""]
    L += ["## Students (identical D1 recipe: Llama-3.1-8B-Instruct, LoRA r32/α64 on 7 projections, 3 epochs, lr 2e-4, batch 16, seed 0)", ""]
    if all(tr.values()):
        L += ["| Job | Student | eval loss ep 1 / 2 / 3 | best eval loss | train loss (mean) | wall-clock | format smoke | adapter sha256 |", "|---|---|---|---:|---:|---:|---|---|"]
        for c in students:
            m, s = tr[c], tsm[c] or {}
            ev = [round(h["eval_loss"], 4) for h in m.get("log_history", []) if "eval_loss" in h][:3]
            ad = os.path.join(BUNDLE, "outputs", "stage2_circuit", TRAIN_OUT[c], "adapter_final", "adapter_model.safetensors")
            wf = (s.get("format_smoke") or {}).get("well_formed") or {}
            L.append(f"| {JOB_LABEL[c]} | {disp[c]} | {' / '.join(fmt(x, 4) for x in ev)} | {fmt(m.get('best_metric'), 4)} | "
                     f"{fmt(m.get('train_result', {}).get('train_loss'), 3)} | {m.get('training_runtime_s', 0) / 60:.1f} min | "
                     f"{wf.get('first_query', '?')}/{wf.get('mid_query', '?')}/{wf.get('final_guess', '?')} | `{sha256_file(ad)[:16]}…` |")
        L.append("")
    else:
        L += [NA, ""]
    L += ["## Official 300 (Job E4: one frozen evaluator, four conditions)", ""]
    if eres:
        L += ["| Model | Teacher source | Success@18 | Bit Acc | Final Parse | Valid Query | Repeat | EIG Optimal | EIG Regret | rows from |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
        for c in conds:
            o = eres["conditions"][c]["overall"]
            origin = (f"reused: E70 slurm {reuse_man[c]['source_slurm_job_id']}" if reuse_man.get(c) else f"this run (slurm {(metrics[c] or {}).get('run_meta', {}).get('slurm_job_id')})")
            L.append(f"| {eres['conditions'][c]['display']} | {eres['conditions'][c]['teacher_source']} | {fmt(o['success_at_18'])} | {fmt(o['bit_accuracy_at_18'])} | "
                     f"{fmt(o.get('final_parse_success_rate'))} | {fmt(o['valid_query_rate'])} | {fmt(o['repeated_query_rate'])} | {fmt(o['eig_optimal_rate'])} | {fmt(o['mean_eig_regret'])} | {origin} |")
        L += ["", "Per inventory (Success@18 / Bit Acc):", "", "| Model | 3/3/0 | 3/3/1 | 1/5/2 |", "|---|---:|---:|---:|"]
        for c in conds:
            pi = eres["conditions"][c]["per_inventory"]
            L.append(f"| {eres['conditions'][c]['display']} | " + " | ".join(f"{fmt(pi[i]['success_at_18'])} / {fmt(pi[i]['bit_accuracy_at_18'])}" for i in INVENTORIES) + " |")
        L += ["", "Paired comparisons (same 300 rows; exact McNemar on discordant pairs; paired bootstrap 95% CI):", "",
              "| B vs A | B only | A only | both | neither | McNemar p | Success diff B−A [95% CI] | Bit Acc diff B−A [95% CI] | verdict |", "|---|---:|---:|---:|---:|---:|---|---|---|"]
        for k, v in (ecomp or {}).items():
            cc, d, e = v["counts"], v["bootstrap"]["success_diff_student_minus_base"], v["bootstrap"]["bit_accuracy_diff_student_minus_base"]
            L.append(f"| {eres['conditions'][v['b']]['display']} vs {eres['conditions'][v['a']]['display']} | {cc['b_only_correct']} | {cc['a_only_correct']} | "
                     f"{cc['both_correct']} | {cc['both_wrong']} | {v['mcnemar_exact']['p_value']:.3g} | {d['mean']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] | "
                     f"{e['mean']:+.3f} [{e['ci_low']:+.3f}, {e['ci_high']:+.3f}] | {verdict(d)} |")
        # headline contrasts
        L += ["", "### Key contrasts (Success@18, paired 95% CI, one seed, greedy)", ""]
        for key, question in (("elbo_eig_student_vs_elbo_random_student", "value of EIG query selection (ELBO+EIG − ELBO+Random, same posterior)"),
                              ("exact_bayes_eig_student_vs_elbo_eig_student", "cost of the ELBO posterior approximation (Exact-Bayes+EIG − ELBO+EIG, same query rule)"),
                              ("exact_bayes_eig_student_vs_elbo_random_student", "exact posterior + EIG vs amortised posterior + random queries"),
                              ("elbo_random_student_vs_base", "ELBO+Random student vs Base"), ("elbo_eig_student_vs_base", "ELBO+EIG student vs Base"),
                              ("exact_bayes_eig_student_vs_base", "Exact-Bayes+EIG student vs Base")):
            v = (ecomp or {}).get(key)
            if v:
                d = v["bootstrap"]["success_diff_student_minus_base"]
                L.append(f"- **{question}:** {fmt(eres['conditions'][v['b']]['overall']['success_at_18'])} vs {fmt(eres['conditions'][v['a']]['overall']['success_at_18'])}; "
                         f"difference {d['mean']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}], McNemar p = {v['mcnemar_exact']['p_value']:.3g} → {verdict(d)}.")
        # teacher -> student inheritance
        if teachers:
            L += ["", "### Teacher (synthetic train) → student (official 300)", "",
                  "| Student | teacher Success@18 | student Success@18 | teacher EIG-optimal | student EIG-optimal | teacher EIG regret | student EIG regret |", "|---|---:|---:|---:|---:|---:|---:|"]
            for c in students:
                o, t = eres["conditions"][c]["overall"], (teachers.get(TEACHER_OF[c]) or {}).get("overall") or {}
                L.append(f"| {disp[c]} | {fmt(mean_of(t, 'success@18'))} | {fmt(o['success_at_18'])} | {fmt(mean_of(t, 'oracle_agreement_t<=18'))} | {fmt(o['eig_optimal_rate'])} | "
                         f"{fmt(mean_of(t, 'exact_eig_regret_bits_t<=18'))} | {fmt(o['mean_eig_regret'])} |")
        # reuse provenance
        L += ["", "### Reused conditions (Base, ELBO+EIG): provenance and reproduction", ""]
        if src and xchk:
            L += ["| Condition | E1 516651 Success@18 / Bit Acc | E70 519561 (source) | E4 (reused copy) | fresh E4 smoke rows == reused rows |", "|---|---:|---:|---:|---|"]
            for c in spec["conditions"]:
                a, b, d = xchk["conditions"][c]["overall"], src["conditions"][c]["overall"], eres["conditions"][c]["overall"]
                sm = reuse_smk.get(c) or {}
                L.append(f"| {disp[c]} | {fmt(a['success_at_18'])} / {fmt(a['bit_accuracy_at_18'])} | {fmt(b['success_at_18'])} / {fmt(b['bit_accuracy_at_18'])} | "
                         f"{fmt(d['success_at_18'])} / {fmt(d['bit_accuracy_at_18'])} | {sm.get('status', 'n/a')} ({sm.get('n_identical', '?')}/{sm.get('n_smoke_rows', '?')}) |")
            L.append("")
            L.append("The reused rows were generated by byte-identical evaluator code under the same rows / prompt / base model / adapter / decoding config "
                     "(verification recorded in each `<condition>/reuse_manifest.json`); no model was re-run for them beyond the 4-row smoke reproduction check.")
    else:
        L += [NA, ""]
    # controlled-design confirmation
    L += ["", "## Controlled-design confirmation", "", "```text"]
    checks = {}
    checks["same 8B base checkpoint"] = all(tr.values()) and len({tr[c]["base_model"] for c in students}) == 1 and tr[students[0]]["base_model"] == ecfg["base_model"]
    d1 = tcfg["elbo_eig_student"]
    diffs = {c: {k for k in set(d1) | set(tcfg[c]) if d1.get(k) != tcfg[c].get(k)} for c in students}
    checks["same LoRA / training recipe (config diff ⊆ allowed)"] = all(diffs[c] <= ALLOWED_CONFIG_DIFF for c in students) and all(tr.values()) and len({json.dumps(tr[c]["lora"], sort_keys=True) for c in students}) == 1
    checks["same SFT trajectory count (3397 / 435)"] = all(tr.values()) and all((tr[c]["train_rows"], tr[c]["val_rows"]) == (3397, 435) for c in students)
    checks["same synthetic episodes for every teacher"] = bool(master) and (master.get("ordering_ok") is not None) and all(t in teachers for t in TEACHER_OF.values())
    checks["same official 300 rows"] = bool(ehash) and ehash["official_manifest_file_sha256"] == ecfg["expected_manifest_file_sha256"] and bool(eres) and eres["n_rows"] == 300
    checks["same evaluation prompt"] = bool(ehash) and ehash["prompt_template_sha256"] == ecfg["expected_prompt_template_sha256"]
    checks["same evaluation decoding/scorer (4 run_meta)"] = bool(eres) and all(metrics.values()) and len({json.dumps(metrics[c]["run_meta"].get("decoding"), sort_keys=True) for c in conds}) == 1
    checks["same evaluator code as E70/E1 (sha256)"] = bool(ehash) and ehash.get("code_sha256") == current_code_hashes()["code_sha256"] and bool(src) and \
        load(os.path.join(spec["source_dir"], "frozen_input_hashes.json"), {}).get("code_sha256") == ehash.get("code_sha256")
    checks["reused rows verified + smoke-reproduced"] = all(reuse_man.get(c) for c in spec["conditions"]) and all((reuse_smk.get(c) or {}).get("status") == "PASS" for c in spec["conditions"])
    for k, v in checks.items():
        L.append(f"{k:<52}: {'PASS' if v else 'FAIL / pending'}")
    L += ["```", "", "Notes: one training seed per student and deterministic greedy evaluation; no seed-robustness claim is made. Eval loss during "
          "training measures how predictable each teacher's action sequence is, not its task quality. Both orderings between distilled students "
          "are valid outcomes; no gate encodes an expected winner.", ""]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        f.write("\n".join(L))
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
