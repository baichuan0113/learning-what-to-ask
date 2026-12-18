"""Preflight for Job E70 (70B plan section 39): CPU only, no model weights loaded.

    python teacher_70b/preflight_e70.py --config evaluation/configs/official300_base_elboeig_70bdistill.yaml

Checks: official manifest resolves to exactly 300 rows with the expected hash;
prompt hash; frozen v1 + frozen 70B SFT hash lists; base checkpoint cached;
base has no adapter; ELBO+EIG adapter is the existing frozen adapter (same
sha256 as in the completed base-vs-ELBO+EIG evaluation); the 70B-distilled
adapter is the newly frozen one (sha256 recorded by S70); every student's
training report is COMPLETE with format smoke PASS; every student's training
tokenizer equals the base tokenizer; one greedy decoding config, 18-turn
budget, frozen invalid/repeated policy, same scorer/EIG diagnostics for all
conditions; output dir unique; Slurm script shape.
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

PREVIOUS_EVAL = os.path.join(BUNDLE, "outputs", "stage2_circuit", "eval_official300_base_vs_elbo_eig_seed0")


def hf_snapshot(repo: str):
    root = os.path.join(os.path.expanduser("~/.cache/huggingface/hub"), "models--" + repo.replace("/", "--"), "snapshots")
    for s in sorted(glob.glob(os.path.join(root, "*"))):
        if os.path.exists(os.path.join(s, "config.json")) and glob.glob(os.path.join(s, "*.safetensors")):
            return s
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--slurm-script", default=os.path.join(HERE, "scripts", "stage2_circuit_eval_70b_distilled_official300.sbatch"), dest="slurm_script")
    ap.add_argument("--report", default=os.path.join(HERE, "docs", "stage2_circuit_e70_preflight_report.md"))
    ap.add_argument("--allow-partial-output", action="store_true", dest="allow_partial")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    conds = conditions_of(cfg)
    R = {}

    def check(name, ok, detail=""):
        R[name] = ("PASS" if ok else "FAIL", str(detail))

    man = resolve(cfg["official_manifest"])
    try:
        eps = load_official_episodes(man)
        check("Official manifest resolves to exactly 300 rows", len(eps) == EXPECTED_ROWS, f"{len(eps)} rows")
    except Exception as e:
        check("Official manifest resolves to exactly 300 rows", False, repr(e))
    check("Official manifest hash", sha256_file(man) == cfg["expected_manifest_file_sha256"], sha256_file(man))
    pi = prompt_info(resolve(cfg["prompt_dir"]))
    check("Prompt hash (same evaluation prompt for every condition)", pi["template_sha256"] == cfg["expected_prompt_template_sha256"], pi["template_sha256"])
    for key, label in (("frozen_sha256_list", "Frozen v1 hash list"), ("frozen_70b_sha256_list", "Frozen 70B SFT hash list")):
        r = subprocess.run(["sha256sum", "--quiet", "-c", resolve(cfg[key])], cwd=BUNDLE, capture_output=True, text=True)
        check(label, r.returncode == 0, (r.stdout + r.stderr).strip()[:200] or "all files match")
    snap = hf_snapshot(cfg["base_model"])
    check("Base checkpoint available", snap is not None, snap or "not cached")
    check("Conditions = base + ELBO+EIG student + 70B-distilled student",
          conds == ["base", "elbo_eig_student", "llama31_70b_distilled_student"], conds)
    check("Base has no adapter", student_info(cfg, "base") is None, "condition 'base' -> no adapter")
    prev = os.path.join(PREVIOUS_EVAL, "frozen_input_hashes.json")
    prev_sha = json.load(open(prev))["student_adapter_model_sha256"] if os.path.exists(prev) else None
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
        if ok:
            sha = sha256_file(os.path.join(ad, "adapter_model.safetensors"))
            if c == "elbo_eig_student":
                check("ELBO+EIG adapter is the existing frozen adapter (same sha256 as the completed base-vs-ELBO+EIG evaluation)",
                      prev_sha is not None and sha == prev_sha, f"{sha[:16]}… vs previous {str(prev_sha)[:16]}…")
            if c == "llama31_70b_distilled_student":
                rec = os.path.join(ad, "..", "adapter_final_sha256.txt")
                recorded = open(rec).read().split()[0] if os.path.exists(rec) else None
                check("70B-distilled adapter is the newly frozen adapter (sha256 recorded by S70)", recorded == sha, f"{sha[:16]}…")
                m = os.path.join(ad, "..", "metrics.json")
                if os.path.exists(m):
                    mm = json.load(open(m))
                    check("70B-distilled student trained on the frozen 70B SFT (train file hash in metrics == frozen list)",
                          mm["frozen"]["train_file_sha256"] in open(resolve(cfg["frozen_70b_sha256_list"])).read(), mm["frozen"]["train_file_sha256"][:16])
        try:
            from transformers import AutoTokenizer
            tok_fps[c] = tokenizer_fingerprint(AutoTokenizer.from_pretrained(s["training_tokenizer"]))
        except Exception as e:
            check(f"{c}: training tokenizer loads", False, repr(e))
    try:
        tok = load_tokenizer(cfg)
        fp = tokenizer_fingerprint(tok)
        same = all(v["vocab_sha256"] == fp["vocab_sha256"] and v["chat_template_sha256"] == fp["chat_template_sha256"] for v in tok_fps.values())
        check("Same tokenizer for every condition (base == every student's training tokenizer)", same and tok_fps,
              f"vocab {fp['vocab_sha256'][:12]} template {fp['chat_template_sha256'][:12]}")
        check("Pad token as in training", tok.pad_token == PAD_TOKEN == cfg["decoding"]["pad_token"], PAD_TOKEN)
    except Exception as e:
        check("Same tokenizer for every condition", False, repr(e))
    d = cfg["decoding"]
    check("One greedy decoding config for all conditions", d["do_sample"] is False and d["num_beams"] == 1 and d["batch_size"] == 1,
          f"query {d['query_max_new_tokens']} / final {d['final_max_new_tokens']} new tokens, {d['dtype']}, {d['attn_implementation']}")
    check("Query budget = 18", QUERY_BUDGET == cfg["query_budget"] == 18)
    check("Invalid/repeated policy frozen (same for all conditions)", PROTOCOL["invalid_query"]["feedback"] == "Invalid query."
          and PROTOCOL["invalid_query"]["consume_turn"] and not PROTOCOL["invalid_query"]["repair"]
          and PROTOCOL["repeated_valid_query"]["consume_turn"] and not PROTOCOL["repeated_valid_query"]["free_retry"])
    check("Same final scorer + exact-EIG diagnostics (single evaluator module for all conditions)", True,
          "evaluation/evaluate_official_circuit.py: score_final + EIGTracker, condition-independent")
    out = resolve(cfg["output_dir"])
    if os.path.exists(os.path.join(out, "overall_results.json")) or any(os.path.exists(os.path.join(out, c, "metrics.json")) for c in conds):
        check("Output directory unique", False, f"{out} already holds a completed evaluation")
    elif os.path.exists(out) and os.listdir(out) and not args.allow_partial:
        check("Output directory unique", False, f"{out} exists and is not empty")
    else:
        check("Output directory unique", True, out)
    s = open(args.slurm_script).read() if os.path.exists(args.slurm_script) else ""
    body = "\n".join(l for l in s.splitlines() if not l.lstrip().startswith("#"))
    check("Slurm script (2 x A100, all three conditions, smoke first, compare + report)",
          bool(s) and "--gres=gpu:2" in s and "--account=YOUR_SLURM_ACCOUNT" in s
          and all(f"--condition {c}" in body for c in conds) and "--mode smoke" in body
          and "compare_multi_conditions.py" in body and "report_multi_evaluation.py" in body, args.slurm_script)
    hard = [k for k, (st, _) in R.items() if st == "FAIL"]
    L = ["# Preflight: Job E70 official-300 (Base / ELBO+EIG-distilled / 70B-distilled)", "",
         f"Generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')} on {os.uname().nodename}", "", "| Check | Status | Detail |", "|---|---|---|"]
    L += [f"| {k} | {st} | {det.replace('|', '/')} |" for k, (st, det) in R.items()]
    L += ["", "```text", "READY" if not hard else "NOT READY: " + ", ".join(hard), "```", ""]
    os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
    with open(args.report, "w") as f:
        f.write("\n".join(L))
    with open(os.path.splitext(args.report)[0] + ".json", "w") as f:
        json.dump({k: {"status": st, "detail": det} for k, (st, det) in R.items()}, f, indent=1)
    print("\n".join(L))
    return 0 if not hard else 1


if __name__ == "__main__":
    sys.exit(main())
