"""Login-node preflight for a v2 evaluation / gate job (CPU only, no model weights loaded).

    python evaluation/official_v2/preflight_v2.py --config evaluation/official_v2/configs/gate1_synthetic200.yaml \
        [--allow-pending-adapters]   # the job is submitted afterok on the training job that produces a student

Checks: rows resolve (official manifest hash / bank split, expected_rows); both prompt templates hashed as pinned;
frozen lists verify; base checkpoint cached; conditions + protocols; students (adapter LoRA r=32, COMPLETE report with
format smoke 8/8/8, frozen adapter hash, training tokenizer == base tokenizer) -- a not-yet-trained adapter is a WARN
with --allow-pending-adapters; one greedy config, per-protocol budgets >= 48/32 and >= 96/640 (the Llama values; a
backbone that tokenizes digits one at a time may declare more); pad token == decoding.pad_token == every student's
training tokenizer and a chat-template self-check (2026-11-10, second backbone); D1 user; 200k diagnostics;
gate rule; pytest (evaluation/official_v2/tests); output dir; Slurm script shape + symlink; wall time.  Ends with
READY FOR SBATCH / NOT READY; writes evaluation/official_v2/docs/<experiment>_preflight.md (+ .json)."""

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
BUNDLE = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["MTP_OFFLINE"] = "1"

from interactive_environment import (NO_PREFERENCE_EPS, PROTOCOL, QUESTION_BUDGET, USER_MODEL, load_episodes,  # noqa: E402
                                     prompt_info, sha256_file)
from model_loader import (budgets_of, conditions_of, is_base, load_tokenizer, load_training_tokenizer,  # noqa: E402
                          protocol_of, resolve, same_tokenizer, student_info, tokenizer_fingerprint)

SCRIPTS_DIR = "/path/to/REPO_ROOT/scripts"
N_SMOKE_FORMAT = 8


def hf_snapshot(repo: str):
    root = os.path.join(os.path.expanduser("~/.cache/huggingface/hub"), "models--" + repo.replace("/", "--"), "snapshots")
    for s in sorted(glob.glob(os.path.join(root, "*"))):
        if os.path.exists(os.path.join(s, "config.json")) and glob.glob(os.path.join(s, "*.safetensors")):
            return s
    return None


def freeze_adapter_hash(adapter_dir: str):
    """adapter_final_sha256.txt next to adapter_final/ (sha256sum -c format): record once, verify afterwards (as v1)."""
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
        for pth, h in now.items():
            f.write(f"{h}  {pth}\n")
    return "recorded now", now[files[0]], True


def training_report_ok(path: str):
    """TRAINING COMPLETE + format smoke-test PASS with 8/8/8 (the three prefixes), as the v1 preflight reads it."""
    if not os.path.exists(path):
        return False, f"missing: {path}"
    txt = open(path).read()
    if "TRAINING COMPLETE" not in txt:
        return False, "no TRAINING COMPLETE"
    import re
    m = re.search(r"format smoke-test\s*=\s*PASS\s*(\{[^}]*\})", txt)
    if not m:
        return False, "no format smoke-test = PASS line"
    try:
        import ast
        d = ast.literal_eval(m.group(1))
    except Exception:                                                        # noqa: BLE001
        return False, "unparseable smoke dict"
    ok = set(d) == {"first_question", "mid_question", "final_recommendation"} and all(int(v) == N_SMOKE_FORMAT for v in d.values())
    return ok, "format smoke-test = PASS 8/8/8" if ok else f"format smoke-test = {d}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--slurm-script", default=None, dest="slurm_script", help="single-script configs; multi-job configs list their scripts under slurm_jobs")
    ap.add_argument("--report", default=None)
    ap.add_argument("--skip-pytest", action="store_true", dest="skip_pytest")
    ap.add_argument("--allow-pending-adapters", action="store_true", dest="allow_pending")
    ap.add_argument("--allow-partial-output", action="store_true", dest="allow_partial")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    report = args.report or os.path.join(HERE, "docs", f"{cfg['experiment_name']}_preflight.md")
    R, hard, warn = {}, [], []

    def check(name, ok, detail="", soft=False):
        R[name] = {"status": "PASS" if ok else ("WARN" if soft else "FAIL"), "detail": str(detail)}
        if not ok:
            (warn if soft else hard).append(name)

    # rows
    try:
        eps = load_episodes(cfg)
        n_tied = sum(e["n_optimal"] > 1 for e in eps)
        check(f"Rows resolve ({cfg['rows']['source']}, expected {cfg['expected_rows']})", len(eps) == int(cfg["expected_rows"]),
              f"{len(eps)} rows, {n_tied} with a tied optimum, source {eps[0].get('row_source')}")
    except Exception as e:                                                       # noqa: BLE001
        check(f"Rows resolve ({cfg['rows']['source']}, expected {cfg['expected_rows']})", False, repr(e))
    man = resolve(cfg["official_manifest"])
    mh = sha256_file(man) if os.path.exists(man) else "missing"
    check("Official manifest file hash", mh == cfg["expected_manifest_file_sha256"], mh)
    check("Rows are not the official rows unless declared so",
          cfg["rows"]["source"] == "official" or "official" not in json.dumps(cfg["rows"]), cfg["rows"])
    # prompts
    for proto, d in cfg["prompt_dirs"].items():
        try:
            pi = prompt_info(resolve(d))
            check(f"Prompt template hash pinned ({proto}: {d})", pi["template_sha256"] == cfg["expected_prompt_template_sha256"][proto], pi["template_sha256"])
        except Exception as e:                                                   # noqa: BLE001
            check(f"Prompt template hash pinned ({proto}: {d})", False, repr(e))
    check("v1 and v2 prompt templates differ", cfg["expected_prompt_template_sha256"]["v1"] != cfg["expected_prompt_template_sha256"]["v2"])
    # frozen lists
    for fl in cfg["frozen_sha256_lists"]:
        p = resolve(fl)
        if os.path.exists(p):
            r = subprocess.run(["sha256sum", "--quiet", "-c", p], cwd=BUNDLE, capture_output=True, text=True)
            check(f"Frozen list verifies: {fl}", r.returncode == 0, (r.stdout + r.stderr).strip()[:200] or f"all {sum(1 for l in open(p) if l.strip())} files match")
        else:
            check(f"Frozen list verifies: {fl}", args.allow_pending, f"{p} missing" + (" (written by the compile job; verified in-job)" if args.allow_pending else ""), soft=args.allow_pending)
    snap = hf_snapshot(cfg["base_model"])
    check("Base checkpoint available locally", snap is not None, snap or "not in ~/.cache/huggingface")
    try:
        conds = conditions_of(cfg)
        check("Conditions + protocols declared", True, {c: protocol_of(cfg, c) for c in conds})
    except Exception as e:                                                       # noqa: BLE001
        conds = list(cfg.get("conditions", []))
        check("Conditions + protocols declared", False, repr(e))
    # students
    tok_fps, adapters = {}, {}
    for c in conds:
        if is_base(cfg, c):
            continue
        s = student_info(cfg, c)
        ad = s["adapter"]
        present = all(os.path.exists(os.path.join(ad, f)) for f in ("adapter_config.json", "adapter_model.safetensors"))
        if present:
            ac = json.load(open(os.path.join(ad, "adapter_config.json")))
            ok = ac.get("base_model_name_or_path") == cfg["base_model"] and ac.get("peft_type") == "LORA" and ac.get("r") == 32
            check(f"{c}: adapter present, LoRA r=32 on {cfg['base_model']}", ok, ad)
            adapters[c] = ad
            ok, det = training_report_ok(s["training_report"])
            check(f"{c}: training report COMPLETE + format smoke 8/8/8", ok, det)
            status, sha, hok = freeze_adapter_hash(ad)
            check(f"{c}: adapter hash frozen (adapter_final_sha256.txt)", hok, f"{status}: {sha[:16]}…")
            if os.path.isdir(s["training_tokenizer"]):
                tok_fps[c] = tokenizer_fingerprint(load_training_tokenizer(s["training_tokenizer"]))
            else:
                check(f"{c}: training tokenizer loads", False, s["training_tokenizer"])
        else:
            check(f"{c}: adapter present, LoRA r=32 on {cfg['base_model']}", args.allow_pending,
                  f"adapter not trained yet: {ad}" + (" (pending; the job checks again at start)" if args.allow_pending else ""), soft=args.allow_pending)
    check("Distinct adapters per student", len(set(adapters.values())) == len(adapters), adapters)
    try:
        from backbones import describe as describe_tokenizer, self_check as template_self_check  # bundle root (2026-11-10)
        tok = load_tokenizer(cfg)
        fp = tokenizer_fingerprint(tok)
        check("Same tokenizer for every condition (base == every trained student's training tokenizer)",
              all(same_tokenizer(v, fp) for v in tok_fps.values()), f"vocab {fp['vocab_sha256'][:12]}; {len(tok_fps)} training tokenizers loaded")
        train_pads = {v["pad_token"] for v in tok_fps.values()}
        train_eos = {v["eos_token"] for v in tok_fps.values()}
        check("Pad token as in training (== decoding.pad_token == every student's training tokenizer; eos equal too)",
              tok.pad_token == cfg["decoding"]["pad_token"] and train_pads <= {tok.pad_token} and train_eos <= {tok.eos_token}
              and tok.pad_token_id != tok.eos_token_id,
              f"pad {tok.pad_token} eos {tok.eos_token}; training tokenizers pad {sorted(train_pads) or '-'} eos {sorted(train_eos) or '-'}")
        probe = [{"role": "system", "content": "S"}, {"role": "user", "content": "U1"}, {"role": "assistant", "content": "A1"},
                 {"role": "user", "content": "U2"}, {"role": "user", "content": "U3"}, {"role": "assistant", "content": "A2"}]
        sc = template_self_check(tok, probe)
        check(f"Chat template ({cfg['decoding'].get('chat_template', 'model_default')}, family {describe_tokenizer(tok)['family']}): "
              "training rendering == per-turn inference prompt", all(v is True for k, v in sc.items() if k != "n_assistant_turns"), sc)
    except Exception as e:                                                       # noqa: BLE001
        check("Same tokenizer for every condition (base == every trained student's training tokenizer)", False, repr(e))
    # protocol
    d = cfg["decoding"]
    b = d["budgets"]
    # 2026-11-10: the Llama budgets are the MINIMUM (a backbone that tokenizes digits one at a time may declare more); same keys
    min_budgets = {"v1": {"question_max_new_tokens": 48, "final_max_new_tokens": 32}, "v2": {"question_max_new_tokens": 96, "final_max_new_tokens": 640}}
    budgets_ok = all(p in b and set(b[p]) == set(min_budgets[p]) and all(int(b[p][k]) >= v for k, v in min_budgets[p].items()) for p in min_budgets)
    check("One greedy decoding config; budgets v1 >= 48/32, v2 >= 96/640 (the Llama values), bf16, sdpa, batch 1",
          d["do_sample"] is False and d["num_beams"] == 1 and d["batch_size"] == 1 and d["dtype"] == "bfloat16" and d["attn_implementation"] == "sdpa"
          and budgets_ok, b)
    check("Question budget = 10", QUESTION_BUDGET == cfg["question_budget"] == PROTOCOL["question_budget"] == 10)
    check("D1 user model (deterministic, no_preference_eps 0.0)", cfg["user_model"] == USER_MODEL and float(cfg["no_preference_eps"]) == NO_PREFERENCE_EPS == 0.0)
    dg = cfg["diagnostics"]
    check("Reference-posterior diagnostics (200000 particles, seed 0, tau 0.1) + belief tracking",
          int(dg["n_particles"]) == 200000 and int(dg["seed"]) == 0 and float(dg["tau"]) == 0.1 and dg.get("belief_tracking") is True, dg)
    check("Smoke rows = 4, bootstrap 10000 resamples seed 0", cfg["smoke"]["rows_per_condition"] == 4 and cfg["bootstrap"]["samples"] == 10000 and cfg["bootstrap"]["seed"] == 0)
    g = cfg.get("gate")
    if g is None:  # official runs declare no gate (their v1 reference is the earlier v1 official run); the finalizer then runs no gate_verdict
        R["Gate rule declared (reference pairs v2 -> v1, min gain, min consistency)"] = {"status": "SKIP", "detail": "no gate: section (official run: finalize -> compare -> report, no gate verdict)"}
    else:
        check("Gate rule declared (reference pairs v2 -> v1, min gain, min consistency)",
              bool(g) and all(b_ in conds and a_ in conds and protocol_of(cfg, b_) == "v2" and protocol_of(cfg, a_) == "v1" for b_, a_ in g["reference_pairs"])
              and 0 < float(g["min_success_gain"]) < 1 and 0 < float(g["min_scores_consistency"]) <= 1, g)
    # pytest
    if args.skip_pytest:
        R["Pytest suite (evaluation/official_v2/tests)"] = {"status": "SKIP", "detail": "--skip-pytest"}
    else:
        t = subprocess.run([sys.executable, "-m", "pytest", os.path.join(HERE, "tests"), "-q", "-p", "no:cacheprovider"], cwd=BUNDLE, capture_output=True, text=True)
        last = [l for l in t.stdout.strip().splitlines() if l.strip()][-1:] or [""]
        check("Pytest suite (evaluation/official_v2/tests)", t.returncode == 0, last[0])
    # output dir
    out = resolve(cfg["output_dir"])
    if os.path.exists(os.path.join(out, "overall_results.json")) or all(os.path.exists(os.path.join(out, c, "metrics.json")) for c in conds):   # 2026-11-10: SOME finalized conditions = a resume, not a completed evaluation
        check("Output directory unique", False, f"{out} already holds a completed evaluation")
    elif os.path.exists(out) and os.listdir(out) and not args.allow_partial:
        check("Output directory unique", False, f"{out} exists and is not empty")
    else:
        check("Output directory unique", True, out)
    # slurm script(s): a single script (smoke -> full -> finalize -> compare -> gate) or, with cfg['slurm_jobs'], several worker
    # scripts (condition subsets, own shard counts) writing into one output dir plus one finalizer (finalize -> compare -> report -> gate)
    rt = cfg["runtime"]
    per = rt["assumed_seconds_per_episode"]
    jobs = cfg.get("slurm_jobs")
    if not jobs:
        gpc = int(rt.get("gpus_per_condition", 1))
        jobs = [{"script": args.slurm_script, "role": "single", "conditions": conds, "gpus_per_condition": gpc}]
    for jb in jobs:
        path = jb["script"] if os.path.isabs(jb["script"]) else os.path.join(BUNDLE, jb["script"])
        s = open(path).read() if os.path.exists(path) else ""
        body = "\n".join(l for l in s.splitlines() if not l.strip().startswith("#"))
        role, jc, gpc = jb.get("role", "single"), list(jb.get("conditions", conds)), int(jb.get("gpus_per_condition", 1))
        n_gpu = len(jc) * gpc if role != "finalizer" else 1
        gate_ok = g is None or "gate_verdict.py" in body  # a gate verdict step is required only when the config declares a gate
        if role == "finalizer":
            ok = "--mode finalize" in body and "compare_multi_conditions.py" in body and "report_multi_evaluation.py" in body and gate_ok
        else:
            ok = ("--mode smoke" in body and "--mode full" in body and (gpc == 1 or ("--shard" in body and f"GPC={gpc}" in body))
                  and all(c in body for c in jc) and (role == "worker" or ("--mode finalize" in body and "compare_multi_conditions.py" in body and gate_ok)))
        check(f"Slurm script {os.path.basename(path)} ({role}: {len(jc)} conditions x {gpc} shard(s) = gpu:{n_gpu}, batch, no sbatch inside)",
              ok and f"--gres=gpu:{n_gpu}" in s and "--partition=batch" in s and "HF_HUB_OFFLINE=1" in body and "sbatch " not in body, path)
        link = os.path.join(SCRIPTS_DIR, os.path.basename(path))
        check(f"Slurm script {os.path.basename(path)} symlinked from ~/paper_distilliation/scripts/", os.path.islink(link) and os.path.realpath(link) == os.path.realpath(path), link)
        if role != "finalizer":
            est_h = max(float(per[protocol_of(cfg, c)]) for c in jc) * int(cfg["expected_rows"]) / gpc / 3600 + 0.5
            check(f"Estimated wall time of {os.path.basename(path)} fits the {rt['wall_limit_hours']} h limit ({gpc} shard(s) per condition)",
                  est_h < float(rt["projection_safety_factor"]) * float(rt["wall_limit_hours"]),
                  f"~{est_h:.1f} h ({cfg['expected_rows']} rows x max {max(float(per[protocol_of(cfg, c)]) for c in jc)} s / {gpc} shards + smoke/loads)")
    R["sbatch NOT executed by this preflight"] = {"status": "PASS", "detail": "submission is a separate, explicit step"}
    ready = not hard
    L = [f"# Preflight: {cfg['experiment_name']} (v2 evaluator)\n", f"Generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')} on {os.uname().nodename} with {sys.executable}\n",
         "| Check | Status | Detail |", "|---|---|---|"] + [f"| {k} | {v['status']} | {v['detail']} |" for k, v in R.items()]
    L += ["", "```text", ("READY FOR SBATCH" + (f" (WARN: {', '.join(warn)})" if warn else "")) if ready else "NOT READY: " + ", ".join(hard), "```", ""]
    if ready:
        L += ["```text", f"Submit:            sbatch [--dependency=afterok:<training job>] {link}", "```", ""]
    os.makedirs(os.path.dirname(os.path.abspath(report)), exist_ok=True)
    with open(report, "w") as f:
        f.write("\n".join(L))
    with open(os.path.splitext(report)[0] + ".json", "w") as f:
        json.dump(R, f, indent=1)
    print("\n".join(L))
    return 0 if ready else 1


if __name__ == "__main__":
    sys.exit(main())
