"""Login-node preflight for a Word Guess evaluation config (CPU only; no model weights loaded).

    python evaluation/official/preflight.py --config evaluation/official/configs/official400_5cond.yaml [--allow-pending-adapters] [--skip-pytest]

Checks: rows resolve (official manifest hash / bank split, expected_rows); prompt template hash pinned; frozen lists verify;
base checkpoint accessible (MTP_BASE_MODEL directory or HF cache); conditions; students (adapter LoRA r=32 on the base,
training report TRAINING COMPLETE with format smoke PASS, adapter hash frozen, training tokenizer == base tokenizer) --
a not-yet-trained adapter is a WARN with --allow-pending-adapters; a format smoke-test PARTIAL is a WARN with
--allow-partial-smoke (2026-09-15: the action-only ablation produced one non-vocabulary 4-letter guess in 17 judged prefixes; the
frozen evaluator scores such an attempt as an invalid, consumed turn, so PARTIAL is a property to measure, not a blocker; FAIL =
no well-formed attempt at all still blocks); one greedy decoding config (>= 256 tokens, bf16, sdpa,
batch 1); pytest; output dir.  Ends with READY FOR SBATCH / NOT READY; writes evaluation/official/docs/<experiment>_preflight.md.

2026-11-10 (rebuttal, second student backbone): the pad-token check compares the evaluation tokenizer with decoding.pad_token and
with every student's SAVED training tokenizer (no module constant); decoding.chat_template is applied by model_loader.load_tokenizer
and backbones.self_check verifies the per-turn rendering invariants; max_new_tokens is a lower bound (>= the paper's 256 / 1024);
MTP_BASE_MODEL must be unset or equal to base_model (or MTP_ALLOW_BASE_MODEL_OVERRIDE=1).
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
from interactive_environment import PROTOCOL, load_episodes, prompt_info_frozen, resolve, sha256_file  # noqa: E402
from model_loader import (conditions_of, is_base, load_tokenizer, load_training_tokenizer, same_tokenizer,  # noqa: E402
                          student_info, tokenizer_fingerprint)
from backbones import TEMPLATES as BACKBONE_TEMPLATES, self_check as template_self_check, template_family  # noqa: E402  (2026-11-10)
from base_model_guard import base_model_guard_status  # noqa: E402  (same guard as model_loader.model_ref_of, reported instead of raised)
from stage2_word_guess.common import base_model_is_local_dir  # noqa: E402

REQUIRED_MAX_NEW_TOKENS = 256
REQUIRED_MAX_NEW_TOKENS_V2 = 1024     # protocol v2 (letter-level scratchpad): turn 2 emits ~700 tokens


def model_available(ref: str) -> tuple:
    if base_model_is_local_dir(ref):
        return bool(glob.glob(os.path.join(ref, "*.safetensors"))), "local directory"
    root = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub", "models--" + ref.replace("/", "--"), "snapshots")
    for s in sorted(glob.glob(os.path.join(root, "*"))):
        if os.path.exists(os.path.join(s, "config.json")) and glob.glob(os.path.join(s, "*.safetensors")):
            return True, s
    return False, "not in the local HF cache"


def freeze_adapter_hash(adapter_dir: str):
    out_dir = os.path.abspath(os.path.join(adapter_dir, ".."))
    rec = os.path.join(out_dir, "adapter_final_sha256.txt")
    files = [os.path.join(adapter_dir, "adapter_model.safetensors"), os.path.join(adapter_dir, "adapter_config.json")]
    now = {f: sha256_file(f) for f in files}
    if os.path.exists(rec):
        recorded = {}
        for line in open(rec):
            parts = line.split()
            if len(parts) == 2:
                recorded[os.path.basename(parts[1])] = parts[0]
        ok = all(recorded.get(os.path.basename(f)) == h for f, h in now.items())
        return ("verified" if ok else "MISMATCH"), now[files[0]], ok
    with open(rec, "w") as f:
        for pth, h in now.items():
            f.write(f"{h}  {pth}\n")
    return "recorded now", now[files[0]], True


def training_report_ok(path: str):
    if not os.path.exists(path):
        return False, f"missing: {path}"
    txt = open(path).read()
    if "TRAINING COMPLETE" not in txt:
        return False, "no TRAINING COMPLETE"
    m = re.search(r"format smoke-test\s*=\s*(PASS|PARTIAL|FAIL)", txt)
    if not m:
        return False, "no format smoke-test line"
    return m.group(1) == "PASS", f"format smoke-test = {m.group(1)}"


def smoke_status(path: str) -> str:
    """PASS / PARTIAL / FAIL / '' (no line) as written in the training report."""
    if not os.path.exists(path):
        return ""
    m = re.search(r"format smoke-test\s*=\s*(PASS|PARTIAL|FAIL)", open(path).read())
    return m.group(1) if m else ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--report", default=None)
    ap.add_argument("--skip-pytest", action="store_true", dest="skip_pytest")
    ap.add_argument("--allow-pending-adapters", action="store_true", dest="allow_pending")
    ap.add_argument("--allow-partial-output", action="store_true", dest="allow_partial")
    ap.add_argument("--allow-partial-smoke", action="store_true", dest="allow_partial_smoke",
                    help="a training-report format smoke-test PARTIAL (some judged prefixes not a well-formed vocabulary attempt) is a WARN, not a FAIL; "
                         "the frozen evaluator scores an invalid attempt as a consumed turn")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    report = args.report or os.path.join(HERE, "docs", f"{cfg['experiment_name']}_preflight.md")
    R, hard, warn = {}, [], []

    def check(name, ok, detail="", soft=False):
        R[name] = {"status": "PASS" if ok else ("WARN" if soft else "FAIL"), "detail": str(detail)}
        if not ok:
            (warn if soft else hard).append(name)

    try:
        eps = load_episodes(cfg)
        check(f"Rows resolve ({cfg['rows']['source']}, expected {cfg['expected_rows']})", len(eps) == int(cfg["expected_rows"]),
              f"{len(eps)} rows, {len({e['vocab_group_id'] for e in eps})} vocabularies, source {eps[0]['row_source']}")
    except Exception as e:  # noqa: BLE001
        check(f"Rows resolve ({cfg['rows']['source']}, expected {cfg['expected_rows']})", False, repr(e))
    man = resolve(cfg["official_manifest"])
    mh = sha256_file(man) if os.path.exists(man) else "missing"
    check("Official manifest file hash", mh == cfg["expected_manifest_file_sha256"], mh)
    pi = None
    try:
        pi = prompt_info_frozen()
        check("Prompt template hash pinned", pi["template_sha256"] == cfg["expected_prompt_template_sha256"], pi["template_sha256"])
    except Exception as e:  # noqa: BLE001
        check("Prompt template hash pinned", False, repr(e))
    for fl in cfg["frozen_sha256_lists"]:
        p = resolve(fl)
        if os.path.exists(p):
            r = subprocess.run(["sha256sum", "--quiet", "-c", p], cwd=BUNDLE, capture_output=True, text=True)
            check(f"Frozen list verifies: {fl}", r.returncode == 0, (r.stdout + r.stderr).strip()[:200] or f"all {sum(1 for l in open(p) if l.strip())} files match")
        else:
            check(f"Frozen list verifies: {fl}", args.allow_pending, f"{p} missing" + (" (written by W-A; verified in-job)" if args.allow_pending else ""), soft=args.allow_pending)
    ok_env, det_env, ref = base_model_guard_status(cfg["base_model"])
    check("MTP_BASE_MODEL consistent with config base_model (unset, equal, or MTP_ALLOW_BASE_MODEL_OVERRIDE=1)", ok_env, det_env)
    ok, det = model_available(ref)
    check("Base checkpoint available locally", ok, f"{ref}: {det}")
    try:
        conds = conditions_of(cfg)
        check("Conditions declared", True, conds)
    except Exception as e:  # noqa: BLE001
        conds = list(cfg.get("conditions", []))
        check("Conditions declared", False, repr(e))
    tok_fps, adapters = {}, {}
    for c in conds:
        if is_base(cfg, c):
            continue
        s = student_info(cfg, c)
        ad = s["adapter"]
        present = all(os.path.exists(os.path.join(ad, f)) for f in ("adapter_config.json", "adapter_model.safetensors"))
        if present:
            ac = json.load(open(os.path.join(ad, "adapter_config.json")))
            ok = ac.get("peft_type") == "LORA" and ac.get("r") == 32 and ac.get("base_model_name_or_path") in (cfg["base_model"], ref)
            check(f"{c}: adapter present, LoRA r=32 on the base model", ok, f"{ad} (base_model_name_or_path {ac.get('base_model_name_or_path')})")
            adapters[c] = ad
            ok, det = training_report_ok(s["training_report"])
            if not ok and args.allow_partial_smoke and smoke_status(s["training_report"]) == "PARTIAL":
                check(f"{c}: training report COMPLETE + format smoke PASS", False,
                      det + " (accepted with --allow-partial-smoke: some judged prefixes were not a well-formed vocabulary attempt; "
                      "the evaluator scores such an attempt as an invalid, consumed turn; see the training report's smoke section)", soft=True)
            else:
                check(f"{c}: training report COMPLETE + format smoke PASS", ok, det)
            status, sha, hok = freeze_adapter_hash(ad)
            check(f"{c}: adapter hash frozen (adapter_final_sha256.txt)", hok, f"{status}: {sha[:16]}…")
            if os.path.isdir(s["training_tokenizer"]):
                tok_fps[c] = tokenizer_fingerprint(load_training_tokenizer(s["training_tokenizer"]))
            else:
                check(f"{c}: training tokenizer loads", False, s["training_tokenizer"])
        else:
            check(f"{c}: adapter present, LoRA r=32 on the base model", args.allow_pending, f"adapter not trained yet: {ad}" + (" (pending; checked again in-job)" if args.allow_pending else ""), soft=args.allow_pending)
    check("Distinct adapters per student", len(set(adapters.values())) == len(adapters), adapters)
    try:
        tok = load_tokenizer(cfg)
        fp = tokenizer_fingerprint(tok)
        check("Same tokenizer for every condition (base == every trained student's training tokenizer)", all(same_tokenizer(v, fp) for v in tok_fps.values()),
              f"vocab {fp['vocab_sha256'][:12]}; {len(tok_fps)} training tokenizers loaded")
        pads = {c: v["pad_token"] for c, v in tok_fps.items()}
        check("Pad token as in training (== decoding.pad_token == every student's saved training tokenizer; != eos)",
              tok.pad_token == cfg["decoding"]["pad_token"] and tok.pad_token_id != tok.eos_token_id and all(p == tok.pad_token for p in pads.values()),
              f"{tok.pad_token} (id {tok.pad_token_id}), eos {tok.eos_token}; training tokenizers: {pads or 'none loaded'}")
        ct = str(cfg["decoding"].get("chat_template", "model_default"))
        try:
            instr = pi["prompts"]["text"] if pi else "Guess the secret five-letter word."
            sc = template_self_check(tok, [{"role": "user", "content": instr}, {"role": "assistant", "content": "<attempt>CRANE</attempt>"},
                                           {"role": "user", "content": "grey, yellow, grey, grey, green"}, {"role": "assistant", "content": "<attempt>SLICE</attempt>"}])
            check(f"Chat template {ct} ({template_family(tok)}): known name; training rendering == inference prompt per turn",
                  ct == "model_default" or ct in BACKBONE_TEMPLATES, ", ".join(f"{k}={v}" for k, v in sc.items()))
        except Exception as e:  # noqa: BLE001
            check(f"Chat template {ct}: known name; training rendering == inference prompt per turn", False, repr(e))
    except Exception as e:  # noqa: BLE001
        check("Same tokenizer for every condition (base == every trained student's training tokenizer)", False, repr(e))
    d = cfg["decoding"]
    check(f"One greedy decoding config; max_new_tokens >= {REQUIRED_MAX_NEW_TOKENS} (v1 conditions; the paper's Llama runs used exactly {REQUIRED_MAX_NEW_TOKENS}), bf16, sdpa, batch 1",
          d["do_sample"] is False and d["num_beams"] == 1 and d["batch_size"] == 1 and d["dtype"] == "bfloat16" and d["attn_implementation"] == "sdpa"
          and int(d["max_new_tokens"]) >= REQUIRED_MAX_NEW_TOKENS, d)
    v2_conds = [c for c in conds if not is_base(cfg, c) and str(cfg["students"][c].get("protocol", "v1")) == "v2"]
    if v2_conds:
        check(f"v2 conditions {v2_conds}: decoding.max_new_tokens_v2 >= {REQUIRED_MAX_NEW_TOKENS_V2} (feedback + check + spelled candidates + attempt)",
              int(d.get("max_new_tokens_v2", 0)) >= REQUIRED_MAX_NEW_TOKENS_V2, d.get("max_new_tokens_v2"))
    check("Turn budget = 40", int(cfg["max_turns"]) == PROTOCOL["max_turns"] == 40)
    check("Smoke rows >= 2, bootstrap 10000 resamples seed 0", cfg["smoke"]["rows_per_condition"] >= 2 and cfg["bootstrap"]["samples"] == 10000 and cfg["bootstrap"]["seed"] == 0)
    if args.skip_pytest:
        R["Pytest suite (evaluation/official/tests)"] = {"status": "SKIP", "detail": "--skip-pytest"}
    else:
        t = subprocess.run([sys.executable, "-m", "pytest", os.path.join(HERE, "tests"), "-q", "-p", "no:cacheprovider"], cwd=BUNDLE, capture_output=True, text=True)
        last = [l for l in t.stdout.strip().splitlines() if l.strip()][-1:] or [""]
        check("Pytest suite (evaluation/official/tests)", t.returncode == 0, last[0])
    out = resolve(cfg["output_dir"])
    if os.path.exists(os.path.join(out, "overall_results.json")) or all(os.path.exists(os.path.join(out, c, "metrics.json")) for c in conds):   # 2026-11-10: SOME finalized conditions = a resume, not a completed evaluation
        check("Output directory unique", False, f"{out} already holds a completed evaluation")
    elif os.path.exists(out) and os.listdir(out) and not args.allow_partial:
        check("Output directory unique", False, f"{out} exists and is not empty (resume needs --allow-partial-output)")
    else:
        check("Output directory unique", True, out)
    ready = not hard
    L = [f"# Preflight: {cfg['experiment_name']} (word evaluator)\n", f"Generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')} on {os.uname().nodename} with {sys.executable}\n",
         "| Check | Status | Detail |", "|---|---|---|"] + [f"| {k} | {v['status']} | {v['detail']} |" for k, v in R.items()]
    L += ["", "```text", ("READY FOR SBATCH" + (f" (WARN: {', '.join(warn)})" if warn else "")) if ready else "NOT READY: " + ", ".join(hard), "```", ""]
    os.makedirs(os.path.dirname(os.path.abspath(report)), exist_ok=True)
    with open(report, "w") as f:
        f.write("\n".join(L))
    with open(os.path.splitext(report)[0] + ".json", "w") as f:
        json.dump(R, f, indent=1)
    print("\n".join(L))
    return 0 if ready else 1


if __name__ == "__main__":
    sys.exit(main())
