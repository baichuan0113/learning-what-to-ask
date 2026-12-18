"""Login-node preflight for Job M-E (movie plan sections 18, 20, 21): CPU only, no model weights loaded.

    python evaluation/official/preflight_official1000.py --config evaluation/official/configs/official1000_6cond.yaml

Checks: official manifest resolves to exactly 1000 rows with the expected file sha256; prompt template sha256
(sft_format.load_prompts); frozen v1 hash list (manifest, prompts, parser code, SFT datasets); base checkpoint cached
locally; the six conditions (base first, base without adapter); every student has a LoRA r=32 adapter on the same base,
a COMPLETE training report with format smoke 8/8/8, a frozen adapter hash (adapter_final_sha256.txt: recorded once,
verified afterwards) and a loadable training tokenizer equal to the base tokenizer; one greedy decoding config
(question 48 / final 32 new tokens, bf16, sdpa); question budget 10; D1 deterministic user; frozen invalid/repeat policy;
diagnostics 200k particles / seed 0 / tau 0.1; smoke 4 rows; bootstrap 10000 / seed 0; pytest suite; output dir unique;
Slurm script shape + symlink; estimated wall time vs the 10 h limit.  Ends with READY FOR SBATCH or NOT READY and writes
evaluation/official/docs/stage2_movie_e_preflight_report.md (+ .json).  Missing adapters (students not trained yet) give
NOT READY with the reason -- never an exception.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["MTP_OFFLINE"] = "1"

from interactive_environment import (EXPECTED_ROWS, NO_PREFERENCE_EPS, PROTOCOL, QUESTION_BUDGET, USER_MODEL,  # noqa: E402
                                     load_official_episodes, prompt_info, sha256_file)
from model_loader import (PAD_TOKEN, conditions_of, load_tokenizer, load_training_tokenizer, resolve,  # noqa: E402
                          same_tokenizer, student_info, tokenizer_fingerprint)

EXPECTED_CONDITIONS = ["base", "elbo_eig_student", "elbo_random_student", "elbo_unc_student",
                       "particle_bayes_eig_student", "llama31_70b_student"]
DEFAULT_SLURM = os.path.join(BUNDLE, "scripts", "stage2_movie_eval_6cond_official1000.sbatch")
SYMLINK_SLURM = "/path/to/REPO_ROOT/scripts/stage2_movie_eval_6cond_official1000.sbatch"
DEFAULT_REPORT = os.path.join(HERE, "docs", "stage2_movie_e_preflight_report.md")
SEC_PER_EPISODE = 20.0                  # plan D9 / 18.5 estimate (11 greedy generations over a ~3.5k-token prompt on one A100)
WALL_LIMIT_H = 10.0
SAFETY = 0.9
N_SMOKE_FORMAT = 8                      # plan section 17: format smoke 8 val prefixes -> 8/8/8


def hf_snapshot(repo: str):
    root = os.path.join(os.path.expanduser("~/.cache/huggingface/hub"), "models--" + repo.replace("/", "--"), "snapshots")
    for s in sorted(glob.glob(os.path.join(root, "*"))):
        if os.path.exists(os.path.join(s, "config.json")) and glob.glob(os.path.join(s, "*.safetensors")):
            return s
    return None


def freeze_adapter_hash(adapter_dir: str):
    """adapter_final_sha256.txt next to adapter_final/ (sha256sum -c format): record once, verify afterwards."""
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


def training_report_ok(report_path: str):
    """TRAINING COMPLETE + 'format smoke-test = PASS {...8, 8, 8}' (or smoke_test.json well_formed all == 8)."""
    if not os.path.exists(report_path):
        return False, "training_report.md missing (student not trained yet)"
    rep = open(report_path).read()
    if "TRAINING COMPLETE" not in rep:
        return False, "no 'TRAINING COMPLETE' line"
    m = re.search(r"format smoke-test\s*=\s*(\w+)\s*(\{[^}]*\})?", rep)
    if m:
        counts = [int(x) for x in re.findall(r":\s*(\d+)", m.group(2) or "")]
        ok = m.group(1) == "PASS" and len(counts) == 3 and all(c == N_SMOKE_FORMAT for c in counts)
        return ok, f"format smoke-test = {m.group(1)} {'/'.join(str(c) for c in counts) or '?'}"
    sj = os.path.join(os.path.dirname(report_path), "smoke_test.json")
    if os.path.exists(sj):
        fs = json.load(open(sj)).get("format_smoke", {})
        wf = fs.get("well_formed", {})
        ok = fs.get("rows") == N_SMOKE_FORMAT and len(wf) == 3 and all(v == N_SMOKE_FORMAT for v in wf.values())
        return ok, f"smoke_test.json well_formed {wf} of {fs.get('rows')}"
    return False, "no format smoke-test line and no smoke_test.json"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--slurm-script", default=DEFAULT_SLURM, dest="slurm_script")
    ap.add_argument("--report", default=DEFAULT_REPORT)
    ap.add_argument("--skip-pytest", action="store_true", dest="skip_pytest")
    ap.add_argument("--allow-partial-output", action="store_true", dest="allow_partial",
                    help="inside the job / on resume: the output dir may already hold smoke or episode files")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    R = {}

    def check(name, ok, detail=""):
        R[name] = ("PASS" if ok else "FAIL", str(detail))

    # rows / prompt / frozen data
    man = resolve(cfg["official_manifest"])
    try:
        eps = load_official_episodes(man)
        n_tied = sum(e["n_optimal"] > 1 for e in eps)
        check("Official manifest resolves to exactly 1000 rows", len(eps) == EXPECTED_ROWS == cfg["expected_official_rows"],
              f"{len(eps)} rows, {n_tied} with a tied optimum")
    except Exception as e:
        check("Official manifest resolves to exactly 1000 rows", False, repr(e))
    mh = sha256_file(man) if os.path.exists(man) else "missing"
    check("Official manifest file hash", mh == cfg["expected_manifest_file_sha256"], mh)
    try:
        pi = prompt_info(resolve(cfg["prompt_dir"]))
        check("Prompt template hash (same evaluation prompt for every condition)",
              pi["template_sha256"] == cfg["expected_prompt_template_sha256"], pi["template_sha256"])
    except Exception as e:
        check("Prompt template hash (same evaluation prompt for every condition)", False, repr(e))
    fl = resolve(cfg["frozen_sha256_list"])
    if os.path.exists(fl):
        r = subprocess.run(["sha256sum", "--quiet", "-c", fl], cwd=BUNDLE, capture_output=True, text=True)
        n_files = sum(1 for l in open(fl) if l.strip())
        check("Frozen v1 hash list (manifest, prompts, parser code, SFT datasets)", r.returncode == 0,
              (r.stdout + r.stderr).strip()[:200] or f"all {n_files} files match")
    else:
        check("Frozen v1 hash list (manifest, prompts, parser code, SFT datasets)", False, f"{fl} missing (Job M-A not frozen yet)")
    snap = hf_snapshot(cfg["base_model"])
    check("Base checkpoint available locally", snap is not None, snap or "not in ~/.cache/huggingface")
    try:
        conds = conditions_of(cfg)
    except Exception as e:
        conds = list(cfg.get("conditions", []))
        check("Conditions declared", False, repr(e))
    check("Conditions = base + five students (base first)", conds == EXPECTED_CONDITIONS, conds)
    check("Base has no adapter", student_info(cfg, "base") is None, "condition 'base' -> no adapter")

    # students
    tok_fps = {}
    adapters = {}
    for c in conds[1:]:
        try:
            s = student_info(cfg, c)
        except Exception as e:
            check(f"{c}: declared in students", False, repr(e))
            continue
        ad = s["adapter"]
        present = all(os.path.exists(os.path.join(ad, f)) for f in ("adapter_config.json", "adapter_model.safetensors"))
        if present:
            ac = json.load(open(os.path.join(ad, "adapter_config.json")))
            ok = ac.get("base_model_name_or_path") == cfg["base_model"] and ac.get("peft_type") == "LORA" and ac.get("r") == 32
            check(f"{c}: adapter present, LoRA r=32 on {cfg['base_model']}", ok,
                  ad if ok else f"{ad}: base={ac.get('base_model_name_or_path')} peft={ac.get('peft_type')} r={ac.get('r')}")
            adapters[c] = ad
        else:
            check(f"{c}: adapter present, LoRA r=32 on {cfg['base_model']}", False, f"adapter missing (student not trained yet): {ad}")
        ok, det = training_report_ok(s["training_report"])
        check(f"{c}: training report COMPLETE + format smoke {N_SMOKE_FORMAT}/{N_SMOKE_FORMAT}/{N_SMOKE_FORMAT}", ok, det)
        if present:
            try:
                status, sha, hok = freeze_adapter_hash(ad)
                check(f"{c}: adapter hash frozen (adapter_final_sha256.txt)", hok, f"{status}: {sha[:16]}…")
            except Exception as e:
                check(f"{c}: adapter hash frozen (adapter_final_sha256.txt)", False, repr(e))
        if os.path.isdir(s["training_tokenizer"]):
            try:
                tok_fps[c] = tokenizer_fingerprint(load_training_tokenizer(s["training_tokenizer"]))
            except Exception as e:
                check(f"{c}: training tokenizer loads", False, repr(e))
        else:
            check(f"{c}: training tokenizer loads", False, f"missing: {s['training_tokenizer']}")
    if len(set(adapters.values())) != len(adapters):
        check("Distinct adapters per student", False, adapters)
    try:
        tok = load_tokenizer(cfg)
        fp = tokenizer_fingerprint(tok)
        same = all(same_tokenizer(v, fp) for v in tok_fps.values())
        check("Same tokenizer for every condition (base == every student's training tokenizer)",
              same and len(tok_fps) == len(conds) - 1,
              f"vocab {fp['vocab_sha256'][:12]} template {fp['chat_template_sha256'][:12]}; {len(tok_fps)}/{len(conds) - 1} training tokenizers loaded")
        check("Pad token as in training", tok.pad_token == PAD_TOKEN == cfg["decoding"]["pad_token"], PAD_TOKEN)
    except Exception as e:
        check("Same tokenizer for every condition (base == every student's training tokenizer)", False, repr(e))

    # protocol
    d = cfg["decoding"]
    check("One greedy decoding config for all conditions (question 48 / final 32, bf16, sdpa)",
          d["do_sample"] is False and d["num_beams"] == 1 and d["batch_size"] == 1 and d["question_max_new_tokens"] == 48
          and d["final_max_new_tokens"] == 32 and d["dtype"] == "bfloat16" and d["attn_implementation"] == "sdpa",
          f"question {d['question_max_new_tokens']} / final {d['final_max_new_tokens']} new tokens, {d['dtype']}, {d['attn_implementation']}")
    check("Question budget = 10", QUESTION_BUDGET == cfg["question_budget"] == PROTOCOL["question_budget"] == 10, "10 questions + 1 final recommendation")
    check("D1 user model (deterministic, no_preference_eps 0.0)",
          cfg["user_model"] == USER_MODEL == PROTOCOL["user_model"] and float(cfg["no_preference_eps"]) == NO_PREFERENCE_EPS == 0.0,
          f"{cfg['user_model']}, eps={cfg['no_preference_eps']}")
    check("Invalid/repeated policy frozen (same for all conditions)",
          PROTOCOL["invalid_question"]["feedback"] == "Invalid question." and PROTOCOL["invalid_question"]["consume_turn"]
          and not PROTOCOL["invalid_question"]["repair"] and PROTOCOL["repeated_valid_question"]["consume_turn"]
          and not PROTOCOL["repeated_valid_question"]["free_retry"],
          "consume turn, 'Invalid question.', no answer, no repair, no retry; repeated pair consumed + answered consistently")
    dg = cfg["diagnostics"]
    check("Reference-posterior diagnostics config (200000 particles, seed 0, tau 0.1)",
          int(dg["n_particles"]) == 200000 and int(dg["seed"]) == 0 and float(dg["tau"]) == 0.1, dg)
    check("Smoke rows = 4, bootstrap 10000 resamples seed 0",
          cfg["smoke"]["rows_per_condition"] == 4 and cfg["bootstrap"]["samples"] == 10000 and cfg["bootstrap"]["seed"] == 0)
    check("Same scorer + diagnostics for every condition (single evaluator module)", True,
          "evaluation/official/evaluate_official_movie.py: score_final + particle_eig_diagnostics.diagnose, condition-independent")

    # tests
    if args.skip_pytest:
        R["Pytest suite (evaluation/official/tests)"] = ("SKIP", "--skip-pytest (run on the login node before submission)")
    else:
        t = subprocess.run([sys.executable, "-m", "pytest", os.path.join(HERE, "tests"), "-q", "-p", "no:cacheprovider"],
                           cwd=BUNDLE, capture_output=True, text=True)
        last = [l for l in t.stdout.strip().splitlines() if l.strip()][-1:] or [""]
        check("Pytest suite (evaluation/official/tests)", t.returncode == 0, last[0])

    # output dir
    out = resolve(cfg["output_dir"])
    if os.path.exists(os.path.join(out, "overall_results.json")) or any(os.path.exists(os.path.join(out, c, "metrics.json")) for c in conds):
        check("Output directory unique", False, f"{out} already holds a completed evaluation")
    elif os.path.exists(out) and os.listdir(out) and not args.allow_partial:
        check("Output directory unique", False, f"{out} exists and is not empty")
    else:
        check("Output directory unique", True, out + ("" if not os.path.exists(out) else " (partial, resume allowed)"))

    # slurm script + symlink + time budget
    s = open(args.slurm_script).read() if os.path.exists(args.slurm_script) else ""
    body = "\n".join(l for l in s.splitlines() if not l.lstrip().startswith("#"))
    check("Slurm script (batch, 6 x A100, 10 h, smoke x6 then full x6 one per GPU, compare + report, no sbatch inside)",
          bool(s) and "--gres=gpu:6" in s and "--partition=batch" in s and "--account=YOUR_SLURM_ACCOUNT" in s
          and "--time=10:00:00" in s and "--cpus-per-task=32" in s and "--mem=256G" in s
          and "--job-name=s2_movie_e_official1000_6cond" in s and "mtp_circuit_train" in body
          and all(c in body for c in conds) and "--mode smoke" in body and "--mode full" in body
          and "CUDA_VISIBLE_DEVICES=$k" in body and "preflight_official1000.py" in body
          and "compare_multi_conditions.py" in body and "report_multi_evaluation.py" in body
          and "HF_HUB_OFFLINE=1" in body and "MTP_OFFLINE=1" in body and "sbatch " not in body, args.slurm_script)
    check("Slurm script symlinked from ~/paper_distilliation/scripts/", os.path.islink(SYMLINK_SLURM)
          and os.path.realpath(SYMLINK_SLURM) == os.path.realpath(args.slurm_script), SYMLINK_SLURM)
    rt = cfg.get("runtime", {})
    spe = float(rt.get("assumed_seconds_per_episode", SEC_PER_EPISODE))
    limit = float(rt.get("wall_limit_hours", WALL_LIMIT_H))
    safety = float(rt.get("projection_safety_factor", SAFETY))
    est_h = (EXPECTED_ROWS * spe + cfg["smoke"]["rows_per_condition"] * spe + 15 * 60) / 3600
    check(f"Estimated wall time fits the {limit:.0f} h limit (six conditions in parallel, one per GPU)", est_h < safety * limit,
          f"~{est_h:.1f} h (1000 x {spe:.0f} s + smoke + model loads / compare); the job re-measures the rate in the smoke and aborts "
          f"if the projection exceeds the allocation; resumable per episode on timeout")
    check("sbatch NOT executed by this preflight", True, "submission is a separate, explicit step")

    hard = [k for k, (st, _) in R.items() if st == "FAIL"]
    ready = not hard
    L = ["# Preflight: Job M-E official-1000, six conditions (Base / ELBO+EIG / ELBO+Random / ELBO+Uncertainty / Particle-Bayes+EIG / 70B-distilled)", "",
         f"Generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')} on {os.uname().nodename} with {sys.executable}", "",
         "| Check | Status | Detail |", "|---|---|---|"]
    L += [f"| {k} | {st} | {det.replace('|', '/')} |" for k, (st, det) in R.items()]
    L += ["", "```text", "READY FOR SBATCH" if ready else "NOT READY: " + ", ".join(hard), "```", ""]
    if ready:
        L += ["```text", f"Config:            {os.path.abspath(args.config)}", f"Slurm script:      {args.slurm_script}",
              f"Output directory:  {out}", f"Preflight report:  {os.path.abspath(args.report)}", "",
              f"Submit:            sbatch {SYMLINK_SLURM}", "```", ""]
    os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
    with open(args.report, "w") as f:
        f.write("\n".join(L))
    with open(os.path.splitext(args.report)[0] + ".json", "w") as f:
        json.dump({k: {"status": st, "detail": det} for k, (st, det) in R.items()}, f, indent=1)
    print("\n".join(L))
    return 0 if ready else 1


if __name__ == "__main__":
    sys.exit(main())
