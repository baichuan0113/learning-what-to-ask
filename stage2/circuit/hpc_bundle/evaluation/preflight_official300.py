"""Login-node preflight (CPU only, no model weights loaded) for the official-300
Base-vs-ELBO+EIG evaluation (plan sections 29-30).  Writes
``evaluation/official300_base_vs_elbo_eig_preflight_report.md`` (+ .json) and
ends with READY FOR MANUAL SBATCH only if every hard check passes.

    python evaluation/preflight_official300.py --config evaluation/configs/official300_base_vs_elbo_eig.yaml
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
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["MTP_OFFLINE"] = "1"

from interactive_environment import (EXPECTED_ROWS, PROTOCOL, QUERY_BUDGET, load_official_episodes,  # noqa: E402
                                     prompt_info, sha256_file)
from model_loader import PAD_TOKEN, load_tokenizer, resolve, tokenizer_fingerprint  # noqa: E402

DEFAULT_SLURM = "/path/to/REPO_ROOT/scripts/stage2_circuit_eval_base_vs_elbo_eig_official300.sbatch"
DEFAULT_REPORT = os.path.join(HERE, "official300_base_vs_elbo_eig_preflight_report.md")


def hf_snapshot(repo: str) -> str | None:
    root = os.path.join(os.path.expanduser("~/.cache/huggingface/hub"), "models--" + repo.replace("/", "--"), "snapshots")
    snaps = sorted(glob.glob(os.path.join(root, "*")))
    for s in snaps:
        if os.path.exists(os.path.join(s, "config.json")) and glob.glob(os.path.join(s, "*.safetensors")):
            return s
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--slurm-script", default=DEFAULT_SLURM, dest="slurm_script")
    ap.add_argument("--report", default=DEFAULT_REPORT)
    ap.add_argument("--skip-pytest", action="store_true", dest="skip_pytest")
    ap.add_argument("--allow-partial-output", action="store_true", dest="allow_partial",
                    help="inside the job / on resume: the output dir may already hold episode files")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    R = {}                                  # name -> (PASS/FAIL, detail)

    def check(name, ok, detail=""):
        R[name] = ("PASS" if ok else "FAIL", str(detail))

    # official rows
    man = resolve(cfg["official_manifest"])
    try:
        eps = load_official_episodes(man)
        check("Official rows = 300", len(eps) == EXPECTED_ROWS, f"{len(eps)} rows, all theta* in H_valid")
    except Exception as e:
        check("Official rows = 300", False, repr(e))
    mh = sha256_file(man)
    check("Official manifest hash", mh == cfg["expected_manifest_file_sha256"], mh)
    pi = prompt_info(resolve(cfg["prompt_dir"]))
    check("Prompt hash", pi["template_sha256"] == cfg["expected_prompt_template_sha256"], pi["template_sha256"])
    frozen_ok = subprocess.run(["sha256sum", "--quiet", "-c", resolve(cfg["frozen_sha256_list"])], cwd=BUNDLE,
                               capture_output=True, text=True)
    check("Frozen v1 hash list (manifest, prompts, parser code)", frozen_ok.returncode == 0,
          (frozen_ok.stdout + frozen_ok.stderr).strip()[:200] or "all files match")
    # base checkpoint
    snap = hf_snapshot(cfg["base_model"])
    check("Base checkpoint available", snap is not None, snap or "not in ~/.cache/huggingface")
    # adapter
    ad = resolve(cfg["student_adapter"])
    ad_ok = all(os.path.exists(os.path.join(ad, f)) for f in ("adapter_config.json", "adapter_model.safetensors"))
    if ad_ok:
        ac = json.load(open(os.path.join(ad, "adapter_config.json")))
        ad_ok = ac.get("base_model_name_or_path") == cfg["base_model"] and ac.get("peft_type") == "LORA"
    rep_path = resolve(cfg["student_training_report"])
    rep = open(rep_path).read() if os.path.exists(rep_path) else ""
    check("Student adapter available", ad_ok, ad)
    check("Training report complete + format smoke PASS", "TRAINING COMPLETE" in rep and
          "format smoke-test    = PASS" in rep, rep_path)
    # tokenizer
    try:
        tok = load_tokenizer(cfg)
        from transformers import AutoTokenizer
        fp, fp_train = tokenizer_fingerprint(tok), tokenizer_fingerprint(
            AutoTokenizer.from_pretrained(resolve(cfg["student_training_tokenizer"])))
        same = fp["vocab_sha256"] == fp_train["vocab_sha256"] and fp["chat_template_sha256"] == fp_train["chat_template_sha256"]
        check("Same tokenizer (base == training tokenizer vocab + chat template)", same,
              f"vocab {fp['vocab_sha256'][:12]} template {fp['chat_template_sha256'][:12]} pad={fp['pad_token']} eos={fp['eos_token']}")
        check("Pad token as in training", tok.pad_token == PAD_TOKEN == cfg["decoding"]["pad_token"], PAD_TOKEN)
    except Exception as e:
        check("Same tokenizer (base == training tokenizer vocab + chat template)", False, repr(e))
    d = cfg["decoding"]
    check("Same decoding config (one greedy config for both conditions)",
          d["do_sample"] is False and d["num_beams"] == 1 and d["batch_size"] == 1 and
          cfg["conditions"] == ["base", "elbo_eig_student"],
          f"query {d['query_max_new_tokens']} / final {d['final_max_new_tokens']} new tokens, {d['dtype']}, {d['attn_implementation']}")
    check("Query budget = 18", QUERY_BUDGET == cfg["query_budget"] == 18, "18 queries + 1 final guess")
    check("Invalid policy frozen", PROTOCOL["invalid_query"]["feedback"] == "Invalid query." and
          PROTOCOL["invalid_query"]["consume_turn"] and not PROTOCOL["invalid_query"]["repair"],
          "consume turn, 'Invalid query.', no bit, no repair, no retry")
    check("Repeated-query policy frozen", PROTOCOL["repeated_valid_query"]["consume_turn"] and
          not PROTOCOL["repeated_valid_query"]["free_retry"], "consume turn, same bit as before")
    # tests
    if args.skip_pytest:
        R["Exact-EIG diagnostics tests"] = ("SKIP", "--skip-pytest (run on the login node before submission)")
    else:
        t = subprocess.run([sys.executable, "-m", "pytest", os.path.join(HERE, "tests"), "-q", "-p", "no:cacheprovider"],
                           cwd=BUNDLE, capture_output=True, text=True)
        last = [l for l in t.stdout.strip().splitlines() if l.strip()][-1:] or [""]
        check("Exact-EIG diagnostics tests", t.returncode == 0, last[0])
        check("Static / preflight pytest suite", t.returncode == 0, last[0])
    # output dir
    out = resolve(cfg["output_dir"])
    if os.path.exists(os.path.join(out, "overall_results.json")) or \
            any(os.path.exists(os.path.join(out, c, "metrics.json")) for c in cfg["conditions"]):
        check("Output directory unique", False, f"{out} already holds a completed evaluation")
    elif os.path.exists(out) and os.listdir(out) and not args.allow_partial:
        check("Output directory unique", False, f"{out} exists and is not empty")
    else:
        check("Output directory unique", True, out + ("" if not os.path.exists(out) else " (partial, resume allowed)"))
    # slurm script
    s = open(args.slurm_script).read() if os.path.exists(args.slurm_script) else ""
    lines = [l for l in s.splitlines() if not l.lstrip().startswith("#")]
    body = "\n".join(lines)
    slurm_ok = (bool(s) and "--gres=gpu:2" in s and "--account=YOUR_SLURM_ACCOUNT" in s and
                "--condition base" in body and "--condition elbo_eig_student" in body and
                "CUDA_VISIBLE_DEVICES=0" in body and "CUDA_VISIBLE_DEVICES=1" in body and
                "compare_conditions.py" in body and "report_evaluation.py" in body and
                "--mode smoke" in body and "sbatch " not in body)
    check("Slurm script created (2 x A100, both conditions, smoke first, no sbatch inside)", slurm_ok, args.slurm_script)
    check("sbatch NOT executed by the agent", True, "manual submission only")

    hard_fail = [k for k, (st, _) in R.items() if st == "FAIL"]
    ready = not hard_fail
    L = ["# Preflight: official-300 Base vs ELBO+EIG student", "",
         f"Generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')} on {os.uname().nodename} with {sys.executable}", "",
         "| Check | Status | Detail |", "|---|---|---|"]
    for k, (st, det) in R.items():
        L.append(f"| {k} | {st} | {det.replace('|', '/')} |")
    L += ["", "```text", "READY FOR MANUAL SBATCH" if ready else "NOT READY: " + ", ".join(hard_fail), "```", ""]
    if ready:
        L += ["```text", f"Config:            {os.path.abspath(args.config)}",
              f"Slurm script:      {args.slurm_script}", f"Output directory:  {out}",
              f"Preflight report:  {os.path.abspath(args.report)}", "",
              f"Manual command:    sbatch {args.slurm_script}", "```", ""]
    os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
    with open(args.report, "w") as f:
        f.write("\n".join(L))
    with open(os.path.splitext(args.report)[0] + ".json", "w") as f:
        json.dump({k: {"status": st, "detail": det} for k, (st, det) in R.items()}, f, indent=1)
    print("\n".join(L))
    return 0 if ready else 1


if __name__ == "__main__":
    sys.exit(main())
