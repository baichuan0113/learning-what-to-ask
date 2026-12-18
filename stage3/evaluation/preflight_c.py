"""Login-node preflight (CPU, no model weights) for a Stage-3 TRACK C evaluation config of ONE task under the canonical envelope
protocol c (stage3 plan rev 2, Appendix A).  Checks: the c_protocol copy is byte-identical to the reference; c unit tests + the
canonical data QC say PASS; the Track C prompt files equal their manifest; rows resolve and the official manifest hash is pinned; prompt template
hashes pinned; the bundle's frozen lists verify; every condition runs under s3 with the plan's budgets; every student's
adapter exists (LoRA r=32 on the base), its hash file verifies, its training report is COMPLETE and its training tokenizer
equals the base tokenizer; base checkpoint cached; output dir unique (or resumable); the evaluator's pytest suite; the
Slurm script shape.  Ends with READY FOR SBATCH / NOT READY; writes stage3/docs/<experiment>_preflight.md (+ .json).

    python stage3/evaluation/preflight_c.py --task circuit --config stage3/evaluation/configs/c_circuit_official300.yaml \
        [--slurm-script stage3/scripts/stage3_c_circuit.sbatch] [--skip-pytest] [--allow-partial-output] [--allow-missing-adapters]
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import importlib
import json
import os
import re
import subprocess
import sys
import time

import yaml

STAGE2 = "/path/to/REPO_ROOT/stage2"
STAGE3 = "/path/to/REPO_ROOT/stage3"
REFERENCE = os.path.join(STAGE3, "evaluation", "c_protocol", "c_protocol.py")
PROMPTS_C = os.path.join(STAGE3, "prompts_c")
EVAL_DIRS = {"circuit": f"{STAGE2}/circuit/hpc_bundle/evaluation", "movie": f"{STAGE2}/movie/hpc_bundle_movie/evaluation/official_v2",
             "word": f"{STAGE2}/word/hpc_bundle_word/evaluation/official"}
BUNDLES = {"circuit": f"{STAGE2}/circuit/hpc_bundle", "movie": f"{STAGE2}/movie/hpc_bundle_movie", "word": f"{STAGE2}/word/hpc_bundle_word"}
TEST_DIRS = {"circuit": "evaluation/tests", "movie": "evaluation/official_v2/tests", "word": "evaluation/official/tests"}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_task_modules(task):
    for name in ("interactive_environment", "s3_protocol", "c_protocol", "model_loader", "sft_format", "sft_format_v2", "metrics"):
        sys.modules.pop(name, None)
    sys.path[:0] = [EVAL_DIRS[task], BUNDLES[task]]
    os.environ["MTP_OFFLINE"] = "1"
    ie = importlib.import_module("interactive_environment")
    s3 = importlib.import_module("c_protocol")
    ml = importlib.import_module("model_loader")
    for m in (ie, s3, ml):
        assert m.__file__.startswith(EVAL_DIRS[task]), m.__file__
    return ie, s3, ml


def hf_snapshot(repo):
    root = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub", "models--" + repo.replace("/", "--"), "snapshots")
    for s in sorted(glob.glob(os.path.join(root, "*"))):
        if os.path.exists(os.path.join(s, "config.json")) and glob.glob(os.path.join(s, "*.safetensors")):
            return s
    return None


def adapter_hash_ok(adapter_dir):
    rec = os.path.join(os.path.abspath(os.path.join(adapter_dir, "..")), "adapter_final_sha256.txt")
    files = {"adapter_model.safetensors": sha256_file(os.path.join(adapter_dir, "adapter_model.safetensors")),
             "adapter_config.json": sha256_file(os.path.join(adapter_dir, "adapter_config.json"))}
    if not os.path.exists(rec):
        return False, f"{rec} missing"
    recorded = {}
    for line in open(rec):
        parts = line.split()
        if len(parts) == 2:
            recorded[os.path.basename(parts[1])] = parts[0]
    ok = all(recorded.get(k) == v for k, v in files.items())
    return ok, ("verified" if ok else "MISMATCH") + f": {files['adapter_model.safetensors'][:16]}…"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(EVAL_DIRS))
    ap.add_argument("--config", required=True)
    ap.add_argument("--slurm-script", default=None, dest="slurm_script")
    ap.add_argument("--report", default=None)
    ap.add_argument("--skip-pytest", action="store_true", dest="skip_pytest")
    ap.add_argument("--allow-partial-output", action="store_true", dest="allow_partial")
    ap.add_argument("--allow-partial-smoke", action="store_true", dest="allow_partial_smoke", help="a training-report format smoke PARTIAL is a WARN (the evaluator scores an invalid action as a consumed turn)")
    ap.add_argument("--allow-missing-adapters", action="store_true", dest="allow_missing", help="pre-submission: a student adapter that a chained training job will produce is a WARN")
    args = ap.parse_args(argv)
    task = args.task
    cfg = yaml.safe_load(open(args.config))
    report = args.report or os.path.join(STAGE3, "docs", f"{cfg['experiment_name']}_preflight.md")
    R, hard, warn = {}, [], []

    def check(name, ok, detail="", soft=False):
        R[name] = {"status": "PASS" if ok else ("WARN" if soft else "FAIL"), "detail": str(detail).replace("|", "/")}
        if not ok:
            (warn if soft else hard).append(name)

    bundle = BUNDLES[task]
    resolve = lambda p: p if os.path.isabs(p) else os.path.join(bundle, p)  # noqa: E731
    # c protocol copy + tests + canonical data QC + prompt files
    copy = os.path.join(EVAL_DIRS[task], "c_protocol.py")
    check("c_protocol.py copy identical to the reference", os.path.exists(copy) and sha256_file(copy) == sha256_file(REFERENCE), copy)
    if args.skip_pytest:
        R["c unit tests"] = {"status": "SKIP", "detail": "--skip-pytest"}
    else:
        t = subprocess.run([sys.executable, "-m", "pytest", os.path.join(STAGE3, "evaluation", "c_protocol"), "-q", "-p", "no:cacheprovider"], capture_output=True, text=True)
        check("c unit tests", t.returncode == 0, ([l for l in t.stdout.splitlines() if l.strip()] or [""])[-1])
    qc = os.path.join(STAGE3, "docs", "canonical_qc.md")
    check("Canonical data QC (100 % round trip) recorded", os.path.exists(qc) and "CANONICAL DATA QC PASS" in open(qc).read(), qc)
    pm = json.load(open(os.path.join(PROMPTS_C, "prompts_c_manifest.json")))
    bad = [k for k, v in pm["files"].items() if not os.path.exists(v["output"]) or sha256_file(v["output"]) != v["output_sha256"] or sha256_file(v["source"]) != v["source_sha256"]]
    check("Track C prompt files equal prompts_c_manifest.json (sources unchanged, outputs unchanged)", not bad, bad or f"{len(pm['files'])} files verified")
    # evaluator modules
    try:
        ie, s3, ml = load_task_modules(task)
        check("Evaluator imports (interactive_environment, s3_protocol, model_loader)", True, EVAL_DIRS[task])
    except Exception as e:  # noqa: BLE001
        check("Evaluator imports (interactive_environment, s3_protocol, model_loader)", False, repr(e))
        ie = s3 = ml = None
    # rows + manifest
    try:
        if task == "circuit":
            eps = ie.load_official_episodes(resolve(cfg["official_manifest"]))
            n_exp = 300
        else:
            eps = ie.load_episodes(cfg)
            n_exp = int(cfg["expected_rows"])
        check(f"Rows resolve (expected {n_exp})", len(eps) == n_exp, f"{len(eps)} rows")
    except Exception as e:  # noqa: BLE001
        check("Rows resolve", False, repr(e))
    man = resolve(cfg["official_manifest"])
    check("Official manifest file hash pinned", os.path.exists(man) and sha256_file(man) == cfg["expected_manifest_file_sha256"], man)
    # prompts: the Track C files, sha256-pinned
    try:
        if task == "circuit":
            pi = ie.prompt_info(resolve(cfg["prompt_dir"]))
            check("Prompt template hash pinned (Track C circuit prompt dir under prompts_c)", pi["template_sha256"] == cfg["expected_prompt_template_sha256"]
                  and os.path.abspath(resolve(cfg["prompt_dir"])).startswith(PROMPTS_C), f"{cfg['prompt_dir']} {pi['template_sha256'][:16]}")
        elif task == "movie":
            d = cfg["prompt_dirs"]["c"]
            pi = ie.prompt_info(resolve(d))
            check("Prompt template hash pinned (Track C movie prompt dir under prompts_c)", pi["template_sha256"] == cfg["expected_prompt_template_sha256"]["c"]
                  and os.path.abspath(resolve(d)).startswith(PROMPTS_C), f"{d} {pi['template_sha256'][:16]}")
        else:
            sys.path.insert(0, BUNDLES[task])
            from stage2_word_guess.common import prompt_info as prompt_info_path
            pi = prompt_info_path(resolve(cfg["prompt_file_c"]))
            check("Prompt template hash pinned (Track C word instruction under prompts_c)", pi["template_sha256"] == cfg["expected_prompt_template_sha256"]
                  and os.path.abspath(resolve(cfg["prompt_file_c"])).startswith(PROMPTS_C), f"{cfg['prompt_file_c']} {pi['template_sha256'][:16]}")
        check("Prompt starts with the task-agnostic wrapper and mentions no native tag", (pi["prompts"]["instruction"] if task != "word" else pi["text"]).startswith(s3.WRAPPER)
              and not any(f"<{t}>" in json.dumps(pi.get("prompts", pi.get("text"))) for t in ("query", "guess", "question", "recommend", "attempt", "belief", "scores")))
    except Exception as e:  # noqa: BLE001
        check("Prompt template hash pinned", False, repr(e))
    # frozen lists
    lists = [cfg["frozen_sha256_list"]] if task == "circuit" else list(cfg["frozen_sha256_lists"])
    for fl in lists:
        p = resolve(fl)
        r = subprocess.run(["sha256sum", "--quiet", "-c", p], cwd=bundle, capture_output=True, text=True)
        check(f"Frozen list verifies: {fl}", r.returncode == 0, (r.stdout + r.stderr).strip()[:200] or "all files match")
    # conditions + protocols + budgets
    try:
        conds = ml.conditions_of(cfg)
        protos = {c: ml.protocol_of(cfg, c) for c in conds}
        check("Conditions declared, every condition under protocol c", all(p == "c" for p in protos.values()), protos)
    except Exception as e:  # noqa: BLE001
        conds = list(cfg.get("conditions", []))
        check("Conditions declared, every condition under protocol c", False, repr(e))
    d = cfg["decoding"]
    if task == "word":
        bud_ok = int(d.get("max_new_tokens_c", 0)) == s3.BUDGETS["word"]["max_new_tokens"]
        bud = d.get("max_new_tokens_c")
    else:
        bud = (d.get("budgets") or {}).get("c")
        bud_ok = bud == s3.BUDGETS[task]
    check(f"c decoding budgets = c_protocol.BUDGETS ({s3.BUDGETS[task]})", bud_ok, bud)
    check("One greedy decoding config (do_sample false, 1 beam, batch 1, bf16, sdpa, seed 0)",
          d["do_sample"] is False and d["num_beams"] == 1 and d["batch_size"] == 1 and d["dtype"] == "bfloat16" and d["attn_implementation"] == "sdpa" and d["seed"] == 0)
    # students
    adapters, tok_fps = {}, {}
    from transformers import AutoTokenizer
    for c in conds:
        s = ml.student_info(cfg, c)
        if s is None:
            continue
        ad = s["adapter"]
        present = all(os.path.exists(os.path.join(ad, f)) for f in ("adapter_config.json", "adapter_model.safetensors"))
        if not present:
            check(f"{c}: adapter present", False, ad + (" (expected from the chained training job)" if args.allow_missing else ""), soft=args.allow_missing)
            continue
        ac = json.load(open(os.path.join(ad, "adapter_config.json")))
        check(f"{c}: adapter is LoRA r=32 on {cfg['base_model']}", ac.get("peft_type") == "LORA" and ac.get("r") == 32
              and ac.get("base_model_name_or_path") == cfg["base_model"], f"{ad} (r={ac.get('r')}, base {ac.get('base_model_name_or_path')})")
        adapters[c] = ad
        ok, det = adapter_hash_ok(ad)
        check(f"{c}: adapter hash file verifies", ok, det)
        rep = s["training_report"]
        txt = open(rep).read() if os.path.exists(rep) else ""
        m = re.search(r"format smoke-test\s*=\s*(PASS|PARTIAL|FAIL)", txt)
        smoke_ok = "TRAINING COMPLETE" in txt and m is not None and m.group(1) == "PASS"
        partial = "TRAINING COMPLETE" in txt and m is not None and m.group(1) == "PARTIAL"
        check(f"{c}: training report COMPLETE + format smoke PASS", smoke_ok or (partial and args.allow_partial_smoke),
              rep + (" (PARTIAL accepted with --allow-partial-smoke)" if partial and args.allow_partial_smoke else ""), soft=(partial and args.allow_partial_smoke))
        if os.path.isdir(s["training_tokenizer"]):
            tok_fps[c] = ml.tokenizer_fingerprint(AutoTokenizer.from_pretrained(s["training_tokenizer"], local_files_only=True))
        else:
            check(f"{c}: training tokenizer dir", False, s["training_tokenizer"])
    check("Distinct adapters per student", len(set(adapters.values())) == len(adapters), {c: os.path.basename(os.path.dirname(a)) for c, a in adapters.items()})
    try:
        tok = ml.load_tokenizer(cfg)
        fp = ml.tokenizer_fingerprint(tok)
        check("Same tokenizer for every condition (base == every student's training tokenizer)",
              all(v["vocab_sha256"] == fp["vocab_sha256"] and v["chat_template_sha256"] == fp["chat_template_sha256"] for v in tok_fps.values()),
              f"vocab {fp['vocab_sha256'][:12]}; {len(tok_fps)} training tokenizers")
        check("Pad token as in training", tok.pad_token == ml.PAD_TOKEN == cfg["decoding"]["pad_token"], ml.PAD_TOKEN)
    except Exception as e:  # noqa: BLE001
        check("Same tokenizer for every condition (base == every student's training tokenizer)", False, repr(e))
    snap = hf_snapshot(cfg["base_model"])
    check("Base checkpoint available locally", snap is not None, snap or "not in the HF cache")
    # output dir
    out = cfg["output_dir"]
    if os.path.exists(os.path.join(out, "overall_results.json")) or any(os.path.exists(os.path.join(out, c, "metrics.json")) for c in conds):
        check("Output directory unique", False, f"{out} already holds a completed evaluation")
    elif os.path.exists(out) and os.listdir(out) and not args.allow_partial:
        check("Output directory unique", False, f"{out} exists and is not empty (resume needs --allow-partial-output)")
    else:
        check("Output directory unique", True, out)
    # evaluator pytest
    if args.skip_pytest:
        R[f"Evaluator pytest ({TEST_DIRS[task]})"] = {"status": "SKIP", "detail": "--skip-pytest"}
    else:
        env = dict(os.environ, MTP_OFFLINE="1")
        t = subprocess.run([sys.executable, "-m", "pytest", TEST_DIRS[task], "-q", "-p", "no:cacheprovider"], cwd=bundle, capture_output=True, text=True, env=env)
        check(f"Evaluator pytest ({TEST_DIRS[task]})", t.returncode == 0, ([l for l in t.stdout.splitlines() if l.strip()] or [""])[-1])
    # slurm script
    if args.slurm_script:
        sp = os.path.abspath(args.slurm_script)
        s = open(sp).read() if os.path.exists(sp) else ""
        body = "\n".join(l for l in s.splitlines() if not l.strip().startswith("#"))
        env_sh = open(os.path.join(STAGE3, "scripts", "stage3_env.sh")).read()
        m = re.search(r"--gres=gpu:(\d+)", s)
        check("Slurm script (batch partition, account, gpu count, offline env, no sbatch inside, driver call)",
              bool(s) and "--partition=batch" in s and "--account=YOUR_SLURM_ACCOUNT" in s and m is not None
              and "HF_HUB_OFFLINE=1" in env_sh and "sbatch " not in body and ("stage3_eval_driver.sh" in body or "prelim" in os.path.basename(sp)) and (f"TASK={task}" in body or "prelim" in os.path.basename(sp))
              and os.path.basename(args.config) in body, f"{sp} (gpu:{m.group(1) if m else '?'})")
    R["sbatch NOT executed by this preflight"] = {"status": "PASS", "detail": "the human submits"}
    ready = not hard
    L = [f"# Stage-3 TRACK C preflight: {cfg['experiment_name']} ({task}, c protocol)", "", f"Generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')} on {os.uname().nodename} with {sys.executable}", "",
         "| Check | Status | Detail |", "|---|---|---|"] + [f"| {k} | {v['status']} | {v['detail']} |" for k, v in R.items()]
    L += ["", "```text", ("READY FOR SBATCH" + (f" (WARN: {', '.join(warn)})" if warn else "")) if ready else "NOT READY: " + ", ".join(hard), "```", ""]
    if ready and args.slurm_script:
        L += ["```text", f"Submit:  sbatch {os.path.abspath(args.slurm_script)}", "```", ""]
    os.makedirs(os.path.dirname(os.path.abspath(report)), exist_ok=True)
    with open(report, "w") as f:
        f.write("\n".join(L))
    with open(os.path.splitext(report)[0] + ".json", "w") as f:
        json.dump(R, f, indent=1)
    print("\n".join(L))
    return 0 if ready else 1


if __name__ == "__main__":
    sys.exit(main())
