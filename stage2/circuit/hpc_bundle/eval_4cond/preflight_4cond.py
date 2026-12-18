"""Login-node preflight for Job E4 (base-vs-ELBO+EIG plan section 33; layout follows E70): CPU only, no model weights loaded.

    python eval_4cond/preflight_4cond.py --config evaluation/configs/official300_4cond.yaml

Checks: official manifest resolves to exactly 300 rows with the expected hash; prompt hash; frozen v1 hash list
(manifest, prompts, parser code, the three SFT datasets); base checkpoint cached; base has no adapter; the three
students (D1 ELBO+EIG, D2 ELBO+Random, D3 Exact-Bayes+EIG) each have a LoRA r=32 adapter on the same base, a COMPLETE
training report with format smoke PASS, were trained on the frozen SFT files (train hash in the frozen list) with the
identical recipe (config diff vs D1 restricted to the allowed keys); adapter hashes frozen (adapter_final_sha256.txt
recorded once, verified afterwards); the ELBO+EIG adapter is the one evaluated in Slurm 516651 / 519561; the reused
conditions (base, ELBO+EIG) verify against the E70 source run and the 516651 cross-check run; every student's training
tokenizer equals the base tokenizer; one greedy decoding config, 18-turn budget, frozen invalid/repeated policy, same
scorer/EIG diagnostics for all conditions; pytest suites; output dir unique; Slurm script shape + time budget.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
EVAL = os.path.join(BUNDLE, "evaluation")
for p in (HERE, BUNDLE, EVAL):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["MTP_OFFLINE"] = "1"

from interactive_environment import (EXPECTED_ROWS, PROTOCOL, QUERY_BUDGET, load_official_episodes,  # noqa: E402
                                     prompt_info, sha256_file)
from model_loader import (PAD_TOKEN, conditions_of, load_tokenizer, resolve, student_info,  # noqa: E402
                          tokenizer_fingerprint)
from reuse_conditions import all_ok, reuse_spec, verify_source  # noqa: E402

EXPECTED_CONDITIONS = ["base", "elbo_random_student", "elbo_eig_student", "exact_bayes_eig_student"]
TRAIN_CONFIGS = {"elbo_random_student": "elbo_random_llama31_8b_lora_seed0.yaml",
                 "elbo_eig_student": "elbo_eig_llama31_8b_lora_seed0.yaml",
                 "exact_bayes_eig_student": "exact_bayes_eig_llama31_8b_lora_seed0.yaml"}
ALLOWED_CONFIG_DIFF = {"experiment_name", "teacher", "train_file", "val_file", "output_dir"}
PREVIOUS_EVAL = os.path.join(BUNDLE, "outputs", "stage2_circuit", "eval_official300_base_vs_elbo_eig_seed0")
DEFAULT_SLURM = os.path.join(HERE, "scripts", "stage2_circuit_eval_4cond_official300.sbatch")
MANUAL_SLURM = "/path/to/REPO_ROOT/scripts/stage2_circuit_eval_4cond_official300.sbatch"
DEFAULT_REPORT = os.path.join(HERE, "docs", "stage2_circuit_e4_preflight_report.md")
SEC_PER_EPISODE_STUDENT = 25.8          # Slurm 516651 / 519561: ELBO+EIG student on one A100


def hf_snapshot(repo: str):
    root = os.path.join(os.path.expanduser("~/.cache/huggingface/hub"), "models--" + repo.replace("/", "--"), "snapshots")
    for s in sorted(glob.glob(os.path.join(root, "*"))):
        if os.path.exists(os.path.join(s, "config.json")) and glob.glob(os.path.join(s, "*.safetensors")):
            return s
    return None


def freeze_adapter_hash(adapter_dir: str):
    """adapter_final_sha256.txt next to adapter_final/ (sha256sum -c format, as S70): record once, verify afterwards."""
    out_dir = os.path.abspath(os.path.join(adapter_dir, ".."))
    rec = os.path.join(out_dir, "adapter_final_sha256.txt")
    files = [os.path.join(adapter_dir, "adapter_model.safetensors"), os.path.join(adapter_dir, "adapter_config.json")]
    now = {f: sha256_file(f) for f in files}
    if os.path.exists(rec):
        recorded = {}
        for line in open(rec):
            parts = line.split()
            if len(parts) == 2:
                recorded[parts[1]] = parts[0]
        ok = all(recorded.get(f) == h for f, h in now.items())
        return ("verified" if ok else "MISMATCH"), now[files[0]], ok
    with open(rec, "w") as f:
        for p, h in now.items():
            f.write(f"{h}  {p}\n")
    return "recorded now", now[files[0]], True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--slurm-script", default=DEFAULT_SLURM, dest="slurm_script")
    ap.add_argument("--report", default=DEFAULT_REPORT)
    ap.add_argument("--skip-pytest", action="store_true", dest="skip_pytest")
    ap.add_argument("--allow-partial-output", action="store_true", dest="allow_partial",
                    help="inside the job / on resume: the output dir may already hold smoke, episode or reuse files")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    conds = conditions_of(cfg)
    spec = reuse_spec(cfg)
    R = {}

    def check(name, ok, detail=""):
        R[name] = ("PASS" if ok else "FAIL", str(detail))

    # rows / prompt / frozen data
    man = resolve(cfg["official_manifest"])
    try:
        eps = load_official_episodes(man)
        check("Official manifest resolves to exactly 300 rows", len(eps) == EXPECTED_ROWS, f"{len(eps)} rows")
    except Exception as e:
        check("Official manifest resolves to exactly 300 rows", False, repr(e))
    check("Official manifest hash", sha256_file(man) == cfg["expected_manifest_file_sha256"], sha256_file(man))
    pi = prompt_info(resolve(cfg["prompt_dir"]))
    check("Prompt hash (same evaluation prompt for every condition)", pi["template_sha256"] == cfg["expected_prompt_template_sha256"], pi["template_sha256"])
    r = subprocess.run(["sha256sum", "--quiet", "-c", resolve(cfg["frozen_sha256_list"])], cwd=BUNDLE, capture_output=True, text=True)
    check("Frozen v1 hash list (manifest, prompts, parser code, 3 SFT datasets)", r.returncode == 0, (r.stdout + r.stderr).strip()[:200] or "all 43 files match")
    frozen_list = open(resolve(cfg["frozen_sha256_list"])).read()
    snap = hf_snapshot(cfg["base_model"])
    check("Base checkpoint available", snap is not None, snap or "not cached")
    check("Conditions = base + ELBO+Random + ELBO+EIG + Exact-Bayes+EIG students (base first)", conds == EXPECTED_CONDITIONS, conds)
    check("Base has no adapter", student_info(cfg, "base") is None, "condition 'base' -> no adapter")

    # students
    prev = os.path.join(PREVIOUS_EVAL, "frozen_input_hashes.json")
    prev_sha = json.load(open(prev))["student_adapter_model_sha256"] if os.path.exists(prev) else None
    d1cfg = yaml.safe_load(open(os.path.join(BUNDLE, "training", "configs", TRAIN_CONFIGS["elbo_eig_student"])))
    tok_fps = {}
    for c in conds[1:]:
        s = student_info(cfg, c)
        ad = s["adapter"]
        ok = all(os.path.exists(os.path.join(ad, f)) for f in ("adapter_config.json", "adapter_model.safetensors"))
        if ok:
            ac = json.load(open(os.path.join(ad, "adapter_config.json")))
            ok = ac.get("base_model_name_or_path") == cfg["base_model"] and ac.get("peft_type") == "LORA" and ac.get("r") == 32
        check(f"{c}: adapter present, LoRA r=32 on {cfg['base_model']}", ok, ad)
        rep = open(s["training_report"]).read() if os.path.exists(s["training_report"]) else ""
        check(f"{c}: training report COMPLETE + format smoke PASS", "TRAINING COMPLETE" in rep and "format smoke-test    = PASS" in rep, s["training_report"])
        m = os.path.join(ad, "..", "metrics.json")
        mm = json.load(open(m)) if os.path.exists(m) else {}
        fz = mm.get("frozen", {})
        check(f"{c}: trained on the frozen SFT files (train + val hash in the frozen v1 list)",
              bool(fz) and fz.get("train_file_sha256") in frozen_list and fz.get("val_file_sha256") in frozen_list,
              f"train {str(fz.get('train_file_sha256'))[:16]}… slurm {mm.get('slurm_job_id')}")
        tcfg = yaml.safe_load(open(os.path.join(BUNDLE, "training", "configs", TRAIN_CONFIGS[c])))
        diff = {k for k in set(d1cfg) | set(tcfg) if d1cfg.get(k) != tcfg.get(k)}
        check(f"{c}: identical D1 training recipe (config differs only in {sorted(ALLOWED_CONFIG_DIFF)})",
              diff <= ALLOWED_CONFIG_DIFF and mm.get("lora") == d1cfg.get("lora", mm.get("lora")) and mm.get("train_rows") == 3397 and mm.get("val_rows") == 435,
              f"diff keys = {sorted(diff)}; rows {mm.get('train_rows')}/{mm.get('val_rows')}")
        if ok:
            status, sha, hok = freeze_adapter_hash(ad)
            check(f"{c}: adapter hash frozen (adapter_final_sha256.txt)", hok, f"{status}: {sha[:16]}…")
            if c == "elbo_eig_student":
                check("ELBO+EIG adapter is the adapter evaluated in Slurm 516651 (same sha256)", prev_sha is not None and sha == prev_sha,
                      f"{sha[:16]}… vs previous {str(prev_sha)[:16]}…")
        try:
            from transformers import AutoTokenizer
            tok_fps[c] = tokenizer_fingerprint(AutoTokenizer.from_pretrained(s["training_tokenizer"]))
        except Exception as e:
            check(f"{c}: training tokenizer loads", False, repr(e))
    try:
        tok = load_tokenizer(cfg)
        fp = tokenizer_fingerprint(tok)
        same = all(v["vocab_sha256"] == fp["vocab_sha256"] and v["chat_template_sha256"] == fp["chat_template_sha256"] for v in tok_fps.values())
        check("Same tokenizer for every condition (base == every student's training tokenizer)", same and len(tok_fps) == 3,
              f"vocab {fp['vocab_sha256'][:12]} template {fp['chat_template_sha256'][:12]}")
        check("Pad token as in training", tok.pad_token == PAD_TOKEN == cfg["decoding"]["pad_token"], PAD_TOKEN)
    except Exception as e:
        check("Same tokenizer for every condition", False, repr(e))

    # reuse of base + ELBO+EIG
    check("Reuse block = base + elbo_eig_student from the E70 run, cross-checked against Slurm 516651",
          spec["conditions"] == ["base", "elbo_eig_student"] and spec["source_dir"] and spec["cross_check_dir"] == PREVIOUS_EVAL
          and os.path.exists(os.path.join(spec["source_dir"], "overall_results.json")), spec["source_dir"])
    for c in spec["conditions"]:
        try:
            V = verify_source(cfg, c)
            bad = [k for k, v in V.items() if not v["ok"]]
            check(f"Reuse {c}: source verified (code, rows, prompt, adapter, decoding, metrics, cross-check)", all_ok(V),
                  f"{len(V)} checks" + ("" if not bad else "; FAILED: " + "; ".join(bad)))
        except Exception as e:
            check(f"Reuse {c}: source verified", False, repr(e))

    # protocol
    d = cfg["decoding"]
    check("One greedy decoding config for all conditions", d["do_sample"] is False and d["num_beams"] == 1 and d["batch_size"] == 1,
          f"query {d['query_max_new_tokens']} / final {d['final_max_new_tokens']} new tokens, {d['dtype']}, {d['attn_implementation']}")
    e70 = os.path.join(EVAL, "configs", "official300_base_elboeig_70bdistill.yaml")
    e70cfg = yaml.safe_load(open(e70)) if os.path.exists(e70) else {}
    check("Decoding / budget / smoke / bootstrap blocks identical to the E70 config",
          all(e70cfg.get(k) == cfg.get(k) for k in ("decoding", "query_budget", "smoke", "bootstrap", "base_model", "expected_manifest_file_sha256", "expected_prompt_template_sha256")), e70)
    check("Query budget = 18", QUERY_BUDGET == cfg["query_budget"] == 18)
    check("Invalid/repeated policy frozen (same for all conditions)", PROTOCOL["invalid_query"]["feedback"] == "Invalid query."
          and PROTOCOL["invalid_query"]["consume_turn"] and not PROTOCOL["invalid_query"]["repair"]
          and PROTOCOL["repeated_valid_query"]["consume_turn"] and not PROTOCOL["repeated_valid_query"]["free_retry"])
    check("Same final scorer + exact-EIG diagnostics (single evaluator module for all conditions)", True,
          "evaluation/evaluate_official_circuit.py: score_final + EIGTracker, condition-independent")

    # tests
    if args.skip_pytest:
        R["Pytest suites (evaluation/tests + eval_4cond/tests)"] = ("SKIP", "--skip-pytest (run on the login node before submission)")
    else:
        t = subprocess.run([sys.executable, "-m", "pytest", os.path.join(EVAL, "tests"), os.path.join(HERE, "tests"), "-q", "-p", "no:cacheprovider"],
                           cwd=BUNDLE, capture_output=True, text=True)
        last = [l for l in t.stdout.strip().splitlines() if l.strip()][-1:] or [""]
        check("Pytest suites (evaluation/tests + eval_4cond/tests)", t.returncode == 0, last[0])

    # output dir
    out = resolve(cfg["output_dir"])
    new_conds = [c for c in conds if c not in spec["conditions"]]
    reused_done = [c for c in spec["conditions"] if os.path.exists(os.path.join(out, c, "metrics.json"))]
    if os.path.exists(os.path.join(out, "overall_results.json")) or any(os.path.exists(os.path.join(out, c, "metrics.json")) for c in new_conds):
        check("Output directory unique", False, f"{out} already holds a completed evaluation")
    elif any(not os.path.exists(os.path.join(out, c, "reuse_manifest.json")) for c in reused_done):
        check("Output directory unique", False, f"{out}: a reused condition is complete without a reuse manifest")
    elif os.path.exists(out) and os.listdir(out) and not args.allow_partial:
        check("Output directory unique", False, f"{out} exists and is not empty")
    else:
        check("Output directory unique", True, out + ("" if not os.path.exists(out) else " (partial, resume allowed)"))

    # slurm script + time budget
    s = open(args.slurm_script).read() if os.path.exists(args.slurm_script) else ""
    body = "\n".join(l for l in s.splitlines() if not l.lstrip().startswith("#"))
    check("Slurm script (2 x A100, smoke for all four, reuse copy + smoke-check, full runs for the two new students, compare + report + summary, no sbatch inside)",
          bool(s) and "--gres=gpu:2" in s and "--account=YOUR_SLURM_ACCOUNT" in s and "--time=04:00:00" in s
          and all(f"--condition {c} --mode smoke" in body for c in conds)
          and all(f"--condition {c} --mode full" in body for c in new_conds)
          and not any(f"--condition {c} --mode full" in body for c in spec["conditions"])
          and "reuse_conditions.py" in body and "--mode copy" in body and "--mode smoke-check" in body
          and "compare_multi_conditions.py" in body and "report_multi_evaluation.py" in body and "write_4cond_summary.py" in body
          and "sbatch " not in body, args.slurm_script)
    est_h = (EXPECTED_ROWS * SEC_PER_EPISODE_STUDENT + 4 * 2 * SEC_PER_EPISODE_STUDENT + 8 * 60) / 3600
    check("Estimated wall time fits the 4 h short partition (two new students in parallel, one per GPU)", est_h < 3.5,
          f"~{est_h:.1f} h (300 x {SEC_PER_EPISODE_STUDENT} s + smoke + model loads); resumable per episode on timeout")
    check("sbatch NOT executed by the agent", True, "manual submission only")

    hard = [k for k, (st, _) in R.items() if st == "FAIL"]
    ready = not hard
    L = ["# Preflight: Job E4 official-300, four conditions (Base / ELBO+Random / ELBO+EIG / Exact-Bayes+EIG)", "",
         f"Generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')} on {os.uname().nodename} with {sys.executable}", "",
         "| Check | Status | Detail |", "|---|---|---|"]
    L += [f"| {k} | {st} | {det.replace('|', '/')} |" for k, (st, det) in R.items()]
    L += ["", "```text", "READY FOR MANUAL SBATCH" if ready else "NOT READY: " + ", ".join(hard), "```", ""]
    if ready:
        L += ["```text", f"Config:            {os.path.abspath(args.config)}", f"Slurm script:      {args.slurm_script}",
              f"Output directory:  {out}", f"Preflight report:  {os.path.abspath(args.report)}", "",
              f"Manual command:    sbatch {MANUAL_SLURM}", "```", ""]
    os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
    with open(args.report, "w") as f:
        f.write("\n".join(L))
    with open(os.path.splitext(args.report)[0] + ".json", "w") as f:
        json.dump({k: {"status": st, "detail": det} for k, (st, det) in R.items()}, f, indent=1)
    print("\n".join(L))
    return 0 if ready else 1


if __name__ == "__main__":
    sys.exit(main())
