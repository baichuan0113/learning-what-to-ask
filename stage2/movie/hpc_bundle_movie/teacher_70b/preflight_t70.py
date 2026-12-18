"""Login-node preflight for Jobs M-T70 / M-S70 (plan sections 16, 20, 21): CPU only, no model weights loaded.

    /path/to/conda/envs/mtp_circuit_train/bin/python teacher_70b/preflight_t70.py [--skip-tests] [--sample-rows 20]

Writes teacher_70b/docs/stage2_movie_t70_preflight.md (+ .json); exit 0 only if READY FOR SBATCH (the agent is
authorised to submit).  Hard checks: teacher config; frozen inputs (episode_bank_main hash, prompt hash, frozen
pre-Job-D v1 hash list verifies, pre-Job-D readiness report READY, Bayesian reference traces + SFT present and paired
with the bank); the 70B checkpoint cached with every shard; the tokenizer (70B == 8B fingerprint, legal strings
tokenise identically in context, longest legal string + stop fits max_tokens, worst-case dialogue fits max_model_len);
the GPU environment (vLLM importable, the trie logits processor binds to vLLM's LogitsProcessor); outputs (no frozen
70B version yet, existing parts only from the identical condition); Slurm scripts + symlinks; the 70B unit tests.
Soft (informational): scratch location / purge, sbatch dry run, runtime estimate, partition state.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("MTP_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from common import (DEFAULT_CONFIG, frozen_manifest_path, frozen_sha256_path, hf_snapshot_dir, hf_snapshot_shards,  # noqa: E402
                    load_config, parts_dir, reference_sft_file, reference_trace_file, resolve, sft_file, trace_file, utc_now)
from master_trace_schema import bank_info, read_jsonl  # noqa: E402
from movie_task import normalize_title, public_view  # noqa: E402
from sft_format import build_messages, load_prompts  # noqa: E402
from structured_decoding import legal_question_map, legal_recommend_map  # noqa: E402

TRAIN_ENV_PYTHON = "/path/to/conda/envs/mtp_circuit_train/bin/python"
T70_SBATCH = os.path.join(BUNDLE, "scripts", "stage2_movie_70b_teacher_data.sbatch")
S70_SBATCH = os.path.join(BUNDLE, "scripts", "stage2_movie_70b_sft_compile.sbatch")
HOME_SCRIPTS = os.path.expanduser("~/paper_distilliation/scripts")
PRE_JOB_D_REPORT = os.path.join(BUNDLE, "docs", "stage2_movie_pre_job_d_report.md")
STUDENT_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
READY_TEXT, NOT_READY_TEXT = "READY FOR SBATCH", "NOT READY"
SCRATCH_PURGE_NOTE = "$SCRATCH is purged after 60 days (checkpoint downloaded 2026-09-10 -> re-download needed after ~2026-11-09)"


class Checks:
    def __init__(self):
        self.rows = []

    def add(self, name: str, ok: bool, detail="", hard: bool = True):
        self.rows.append({"check": name, "ok": bool(ok), "detail": detail if isinstance(detail, str) else json.dumps(detail),
                          "hard": hard})
        print(f"  [{'PASS' if ok else ('FAIL' if hard else 'WARN')}] {name}: {self.rows[-1]['detail'][:160]}", flush=True)

    @property
    def ready(self) -> bool:
        return all(r["ok"] for r in self.rows if r["hard"])


def count_lines(path: str) -> int:
    with open(path, "rb") as f:
        return sum(1 for l in f if l.strip())


def sbatch_directives(path: str) -> dict:
    d = {}
    for line in open(path):
        m = re.match(r"#SBATCH\s+--([\w-]+)(?:=|\s+)(\S+)", line.strip())
        if m:
            d[m.group(1)] = m.group(2)
    return d


def run(cmd, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--skip-tests", action="store_true", dest="skip_tests")
    ap.add_argument("--sample-rows", type=int, default=20, dest="sample_rows", help="bank rows for the tokenizer checks")
    ap.add_argument("--report", default=os.path.join(HERE, "docs", "stage2_movie_t70_preflight.md"))
    args = ap.parse_args(argv)
    t_start = time.time()
    C = Checks()
    cfg = load_config(args.config)
    dec, eng = cfg["decoding"], cfg["engine"]
    info = {"generated_utc": utc_now(), "host": os.uname().nodename, "python": sys.executable, "config": cfg["_config_path"],
            "config_sha256": cfg["_config_sha256"]}

    # ------------------------------------------------------------------ 1. teacher config
    print("1. teacher config", flush=True)
    C.add("teacher = meta-llama/Llama-3.1-70B-Instruct @ pinned revision, seed 0",
          cfg["teacher_model"] == "meta-llama/Llama-3.1-70B-Instruct" and bool(cfg.get("teacher_revision")) and int(cfg["teacher_seed"]) == 0,
          f"{cfg['teacher_model']} @ {cfg['teacher_revision']}")
    C.add("greedy decoding, legal-string 'choice' constraints, exact trie engine, BF16, TP=4",
          dec["do_sample"] is False and float(dec["temperature"]) == 0.0 and dec["question_constraint"] == "choice"
          and dec["final_constraint"] == "choice" and eng.get("constraint_engine") == "trie_logits_processor"
          and eng["dtype"] == "bfloat16" and int(eng["tensor_parallel_size"]) == 4,
          {k: dec[k] for k in ("temperature", "question_constraint", "final_constraint", "question_max_tokens", "final_max_tokens")})
    C.add("protocol: deterministic user (D1), 10 questions, eps 0, splits train/val/synthetic_test, SFT from train/val only",
          cfg["user_model"] == "deterministic" and int(cfg["question_budget"]) == 10 and float(cfg["no_preference_eps"]) == 0.0
          and cfg["splits"] == ["train", "val", "synthetic_test"] and cfg["sft_splits"] == ["train", "val"], cfg["splits"])

    # ------------------------------------------------------------------ 2. frozen inputs
    print("2. frozen inputs", flush=True)
    bank_dir = resolve(cfg["bank"])
    bank = bank_info(bank_dir) if os.path.exists(os.path.join(bank_dir, "bank_manifest.json")) else None
    C.add("episode_bank_main present with the pinned manifest hash", bank is not None and bank["bank_manifest_hash"] == cfg.get("expected_bank_manifest_sha256"),
          {"bank": cfg["bank"], "hash": bank["bank_manifest_hash"][:16] + "..." if bank else None, "splits": bank["splits"] if bank else None})
    n_total = sum(bank["splits"][s] for s in cfg["splits"]) if bank else 0
    prompts = load_prompts()
    C.add("prompt template hash == expected", prompts["template_sha256"] == cfg["expected_prompt_template_sha256"], prompts["template_sha256"][:16] + "...")
    fz = resolve(cfg["frozen_sha256_list"])
    if os.path.exists(fz):
        r = run(["sha256sum", "--quiet", "-c", fz], cwd=BUNDLE)
        C.add("frozen pre-Job-D v1 hash list verifies (sha256sum -c)", r.returncode == 0, (r.stdout + r.stderr).strip()[-200:] or f"{count_lines(fz)} files OK")
    else:
        C.add("frozen pre-Job-D v1 hash list verifies (sha256sum -c)", False, f"{fz} missing -- Job M-A (phase J) not complete")
    if os.path.exists(PRE_JOB_D_REPORT):
        txt = open(PRE_JOB_D_REPORT).read()
        C.add("pre-Job-D readiness report: READY", "Overall status: **READY**" in txt, os.path.relpath(PRE_JOB_D_REPORT, BUNDLE))
    else:
        C.add("pre-Job-D readiness report: READY", False, f"{os.path.relpath(PRE_JOB_D_REPORT, BUNDLE)} missing (Job M-A phase K)")
    ref_ok, ref_detail = True, {}
    for split in cfg["splits"]:
        n_bank = bank["splits"][split] if bank else None
        for t in cfg.get("reference_teachers", [cfg["reference_teacher"]]):
            p = reference_trace_file(cfg, split, t)
            if not os.path.exists(p):
                ref_ok = False
                ref_detail[f"{split}/{t}"] = "missing"
                continue
            if t == cfg["reference_teacher"] and bank is not None:
                raw_ids = [json.loads(l)["episode_id"] for l in open(os.path.join(bank_dir, f"{split}.jsonl")) if l.strip()]
                ref_ids = [r["episode_id"] for r in read_jsonl(p)]
                same = ref_ids == raw_ids
                ref_ok &= same
                ref_detail[f"{split}/{t}"] = f"{len(ref_ids)} rows, ids {'==' if same else '!='} bank"
            else:
                n = count_lines(p)
                ref_ok &= (n == n_bank)
                ref_detail[f"{split}/{t}"] = f"{n} rows"
    C.add("Bayesian reference Master Traces present for every split / teacher, paired with the bank", ref_ok, ref_detail)
    sft_ok, sft_detail = True, {}
    for split in cfg["sft_splits"]:
        p = reference_sft_file(cfg, split)
        if os.path.exists(p):
            n = count_lines(p)
            sft_ok &= (bank is not None and n == bank["splits"][split])
            sft_detail[split] = f"{n} rows"
        else:
            sft_ok, sft_detail[split] = False, "missing"
    C.add(f"Bayesian reference SFT ({cfg['reference_teacher']}) present with the bank row counts", sft_ok, sft_detail)

    # ------------------------------------------------------------------ 3. checkpoint
    print("3. teacher checkpoint", flush=True)
    snap = hf_snapshot_dir(cfg["teacher_model"], cfg["teacher_revision"])
    shards = hf_snapshot_shards(snap) if snap else None
    C.add("70B checkpoint cached at the pinned revision with every safetensors shard",
          bool(snap) and shards["n_shards"] > 0 and not shards["missing"],
          {"snapshot": snap, "shards": shards["n_shards"] if shards else None, "missing": shards["missing"] if shards else None,
           "GiB": round(shards["bytes"] / 2 ** 30) if shards else None})
    if snap:
        needed = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"]
        C.add("checkpoint has config / generation_config / tokenizer files", all(os.path.exists(os.path.join(snap, f)) for f in needed), needed)
        C.add("checkpoint location (scratch purge)", True, f"{shards['realpath']} -- on_scratch={shards['on_scratch']}; {SCRATCH_PURGE_NOTE}", hard=False)
    info["checkpoint"] = {"snapshot": snap, "shards": shards}

    # ------------------------------------------------------------------ 4. tokenizer / legal strings / context length
    print("4. tokenizer, legal strings, context length", flush=True)
    try:
        from transformers import AutoTokenizer
        from teacher_backends import tokenizer_fingerprint
        tok = AutoTokenizer.from_pretrained(cfg["teacher_model"], revision=cfg["teacher_revision"], local_files_only=True)
        tok8 = AutoTokenizer.from_pretrained(STUDENT_MODEL, local_files_only=True)
        f70, f8 = tokenizer_fingerprint(tok), tokenizer_fingerprint(tok8)
        C.add("70B tokenizer == 8B student tokenizer (vocab + chat template fingerprint)",
              f70["vocab_sha256"] == f8["vocab_sha256"] and f70["chat_template_sha256"] == f8["chat_template_sha256"],
              {"vocab": f70["vocab_sha256"][:12], "chat_template": f70["chat_template_sha256"][:12], "eos": f70["eos_token"]})
        tail = "<|start_header_id|>assistant<|end_header_id|>\n\n"
        header = tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False, add_generation_prompt=True)
        C.add("chat template ends the generation prompt with the assistant header", header.endswith(tail), repr(header[-60:]))
        rows = []
        for split in cfg["splits"]:
            with open(os.path.join(bank_dir, f"{split}.jsonl")) as f:
                for k, l in enumerate(f):
                    if k >= args.sample_rows:
                        break
                    rows.append(json.loads(l))
        mism, qmax, fmax, n_str = 0, 0, 0, 0
        worst_prompt, worst_dialogue = 0, 0
        for raw in rows:
            pub = public_view(raw)
            seen = [normalize_title(t) for t in pub["seen_movies_names"]]
            unseen = [normalize_title(t) for t in pub["unseen_movies_names"]]
            qmap = legal_question_map(seen, set())
            rmap = legal_recommend_map(unseen)
            qlen = {}
            for s in qmap:
                ids = tok(s, add_special_tokens=False)["input_ids"]
                mism += tok(tail + s, add_special_tokens=False)["input_ids"][-len(ids):] != ids
                qlen[s] = len(ids)
                n_str += 1
            qmax = max(qmax, max(qlen.values()))
            flen = {}
            for s in rmap:
                ids = tok(s, add_special_tokens=False)["input_ids"]
                mism += tok(tail + s, add_special_tokens=False)["input_ids"][-len(ids):] != ids
                flen[s] = len(ids)
                n_str += 1
            fmax = max(fmax, max(flen.values()))
            # worst-case dialogue: the 10 longest questions on distinct pairs, longest answers, longest recommendation
            inter, used = [], set()
            for s in sorted(qmap, key=lambda x: -qlen[x]):
                i, j = qmap[s]
                if (min(i, j), max(i, j)) in used:
                    continue
                used.add((min(i, j), max(i, j)))
                inter.append([i, j, "No Preference"])
                if len(inter) == int(cfg["question_budget"]):
                    break
            final_idx = rmap[max(rmap, key=lambda x: flen[x])]
            msgs = build_messages(prompts, pub, inter, final_idx)
            n_prompt = len(tok.apply_chat_template(msgs[:-1], tokenize=True, add_generation_prompt=True))
            n_full = len(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False))
            worst_prompt, worst_dialogue = max(worst_prompt, n_prompt), max(worst_dialogue, n_full)
        C.add(f"legal strings tokenise identically in context ({n_str} strings, {len(rows)} rows)", mism == 0, {"mismatches": mism})
        C.add("longest legal string + stop token fits max_tokens (question / final)",
              qmax + 1 <= int(dec["question_max_tokens"]) and fmax + 1 <= int(dec["final_max_tokens"]),
              {"question_tokens_max": qmax, "question_max_tokens": dec["question_max_tokens"], "final_tokens_max": fmax, "final_max_tokens": dec["final_max_tokens"]})
        C.add("worst-case final prompt + final_max_tokens <= max_model_len", worst_prompt + int(dec["final_max_tokens"]) <= int(eng["max_model_len"]),
              {"worst_final_prompt_tokens": worst_prompt, "worst_full_dialogue_tokens": worst_dialogue, "max_model_len": eng["max_model_len"]})
        C.add("worst-case full dialogue <= 4096 (student max_seq_length, D8)", worst_dialogue <= 4096, {"worst_full_dialogue_tokens": worst_dialogue})
        info["tokens"] = {"question_tokens_max": qmax, "final_tokens_max": fmax, "worst_final_prompt_tokens": worst_prompt,
                          "worst_full_dialogue_tokens": worst_dialogue}
    except Exception as e:
        C.add("tokenizer checks", False, f"{type(e).__name__}: {e}")

    # ------------------------------------------------------------------ 5. GPU environment
    print("5. GPU environment (mtp_circuit_train)", flush=True)
    C.add("mtp_circuit_train python exists", os.path.exists(TRAIN_ENV_PYTHON), TRAIN_ENV_PYTHON)
    probe = ("import sys; sys.path.insert(0, %r); import torch, vllm, transformers, legal_logits_processor as L; "
             "print('torch', torch.__version__, 'cuda', torch.version.cuda, 'vllm', vllm.__version__, 'transformers', transformers.__version__, "
             "'trie_binds_vllm', L.LogitsProcessor is not object)" % HERE)
    r = run([TRAIN_ENV_PYTHON, "-c", probe], cwd=BUNDLE, env={**os.environ, "PYTHONPATH": f"{HERE}:{BUNDLE}"})
    out = (r.stdout or "").strip().splitlines()
    last = out[-1] if out else (r.stderr or "").strip()[-300:]
    C.add("vLLM + torch(cuda) importable; legal_logits_processor binds to vLLM's LogitsProcessor",
          r.returncode == 0 and "trie_binds_vllm True" in last, last)
    info["gpu_env"] = last

    # ------------------------------------------------------------------ 6. outputs
    print("6. output locations", flush=True)
    frozen_exists = os.path.exists(frozen_manifest_path(cfg)) or os.path.exists(frozen_sha256_path(cfg))
    C.add(f"frozen 70B SFT version '{cfg['frozen_version']}' does not exist yet (else bump the version)", not frozen_exists,
          os.path.relpath(frozen_sha256_path(cfg), BUNDLE))
    existing = {}
    foreign = None
    try:
        from generate_70b_master_traces import part_complete
        for split in cfg["splits"]:
            pdir = parts_dir(cfg, split)
            parts = sorted(os.listdir(pdir)) if os.path.isdir(pdir) else []
            done = 0
            for name in parts:
                m = re.match(r"part_(\d+)_(\d+)\.jsonl$", name)
                if m and bank is not None:
                    done += part_complete(os.path.join(pdir, name), int(m.group(2)) - int(m.group(1)), cfg, bank, prompts["template_sha256"])
            existing[split] = {"parts": len(parts), "complete_same_condition": done, "merged": os.path.exists(trace_file(cfg, split))}
    except RuntimeError as e:
        foreign = str(e)
    C.add("existing 70B parts (resume) were produced under the identical teacher condition", foreign is None, foreign or existing)
    sft_present = any(os.path.exists(sft_file(cfg, s)) for s in cfg["sft_splits"])
    C.add("no unfrozen 70B SFT files present (compile_70b_sft refuses to overwrite without --force)", not sft_present,
          {s: os.path.exists(sft_file(cfg, s)) for s in cfg["sft_splits"]}, hard=False)

    # ------------------------------------------------------------------ 7. Slurm scripts
    print("7. Slurm scripts", flush=True)
    for label, path, want in (("T70", T70_SBATCH, {"partition": "batch", "gres": "gpu:4", "cpus-per-task": "32", "mem": "256G", "time": "04:00:00"}),
                              ("S70", S70_SBATCH, {"partition": "batch", "gres": "gpu:1", "time": "01:00:00"})):
        if not os.path.exists(path):
            C.add(f"{label} sbatch script present", False, path)
            continue
        d = sbatch_directives(path)
        ok = all(d.get(k) == v for k, v in want.items()) and d.get("account") == "YOUR_SLURM_ACCOUNT" \
            and d.get("output", "").startswith(os.path.join(BUNDLE, "logs"))
        C.add(f"{label} sbatch directives ({', '.join(f'{k}={v}' for k, v in want.items())}, account, logs under the bundle)", ok, d)
        link = os.path.join(HOME_SCRIPTS, os.path.basename(path))
        C.add(f"{label} symlink in ~/paper_distilliation/scripts resolves to the bundle script",
              os.path.islink(link) and os.path.realpath(link) == os.path.realpath(path), link)
        r = run(["sbatch", "--test-only", path], cwd=BUNDLE)
        C.add(f"{label} sbatch --test-only accepted", r.returncode == 0, (r.stderr or r.stdout).strip()[-200:], hard=False)
    # the S70 job runs the student preflight for D5; that script must exist too
    d5 = os.path.join(BUNDLE, "scripts", "stage2_movie_train_llama31_70b_instruct_llama31_8b.sbatch")
    C.add("D5 student training script + config present (used by the S70 student preflight)",
          os.path.exists(d5) and os.path.exists(resolve(cfg["student_train_config"])), {"sbatch": os.path.relpath(d5, BUNDLE), "config": cfg["student_train_config"]})

    # ------------------------------------------------------------------ 8. unit tests
    print("8. unit tests (teacher_70b/tests, mtp_circuit_train)", flush=True)
    if args.skip_tests:
        C.add("70B unit tests", True, "skipped (--skip-tests)", hard=False)
    else:
        t0 = time.time()
        r = run([TRAIN_ENV_PYTHON, "-m", "pytest", "teacher_70b/tests", "-q", "-p", "no:cacheprovider"], cwd=BUNDLE,
                env={**os.environ, "MTP_OFFLINE": "1", "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "1"})
        tail = (r.stdout or "").strip().splitlines()[-1:] or [(r.stderr or "").strip()[-200:]]
        m = re.search(r"(\d+) passed", tail[0])
        C.add("70B unit tests pass (rollout / SFT pipeline / legal logits processor)", r.returncode == 0 and bool(m) and "failed" not in tail[0],
              f"{tail[0]} ({time.time() - t0:.0f} s)")

    # ------------------------------------------------------------------ 9. runtime estimate + partition (informational)
    print("9. runtime estimate", flush=True)
    sm = cfg.get("smoke", {})
    b = int(cfg["question_budget"])
    t0_tokens = info.get("tokens", {}).get("worst_final_prompt_tokens", 3700)
    gens = n_total * (b + 1)
    prompt_tokens_no_cache = n_total * t0_tokens * (b + 1)          # upper bound: every turn re-prefilled
    new_tokens = n_total * (b * (info.get("tokens", {}).get("question_tokens_max", 25) + 1) + info.get("tokens", {}).get("final_tokens_max", 13) + 1)
    pre, decd = float(sm.get("assumed_prefill_tokens_per_s", 4500)), float(sm.get("assumed_decode_tokens_per_s", 1800))
    h_upper = prompt_tokens_no_cache / pre / 3600 + new_tokens / decd / 3600
    h_cached = (n_total * t0_tokens + prompt_tokens_no_cache * 0.05) / pre / 3600 + new_tokens / decd / 3600
    C.add("runtime estimate vs the 4 h T70 limit (informational; the smoke benchmark measures it)", True,
          {"episodes": n_total, "generations": gens, "hours_no_prefix_cache_upper_bound": round(h_upper, 2),
           "hours_with_prefix_cache": round(h_cached, 2), "resumable": "yes (atomic waves; re-submit on timeout)"}, hard=False)
    r = run(["sinfo", "-p", "batch", "--noheader", "-o", "%D %t"])
    C.add("batch partition state (nodes by state)", True, (r.stdout or r.stderr).strip().replace("\n", "; ")[:200], hard=False)

    # ------------------------------------------------------------------ report
    ready = C.ready
    rep = {"status": READY_TEXT if ready else NOT_READY_TEXT, "checks": C.rows, "info": info, "elapsed_s": time.time() - t_start}
    os.makedirs(os.path.dirname(args.report), exist_ok=True)
    with open(args.report[:-3] + ".json" if args.report.endswith(".md") else args.report + ".json", "w") as f:
        json.dump(rep, f, indent=1)
    L = [f"# Jobs M-T70 / M-S70 preflight (login node {info['host']}, {info['generated_utc']})", "",
         f"Teacher `{cfg['teacher_model']}` @ `{cfg['teacher_revision']}`; config `{os.path.relpath(cfg['_config_path'], BUNDLE)}` (sha256 `{cfg['_config_sha256'][:16]}…`).", "",
         "| check | status | detail |", "|---|---|---|"]
    for r_ in C.rows:
        st = "PASS" if r_["ok"] else ("FAIL" if r_["hard"] else "WARN")
        L.append(f"| {r_['check']} | {st} | {r_['detail'].replace('|', '/')[:300]} |")
    hard_fail = [r_["check"] for r_ in C.rows if r_["hard"] and not r_["ok"]]
    L += ["", "```text", READY_TEXT if ready else NOT_READY_TEXT + ": " + "; ".join(hard_fail),
          "Submit: bash teacher_70b/submit_pipeline.sh          # T70 -> S70 (afterok); add --with-d5 to chain the student",
          f"Estimated T70 wall: {rep['checks'][-2]['detail'][:200]}", "```", ""]
    with open(args.report, "w") as f:
        f.write("\n".join(L))
    print((READY_TEXT if ready else NOT_READY_TEXT + ": " + "; ".join(hard_fail)) + f" -> {args.report}", flush=True)
    return 0 if ready else 1


if __name__ == "__main__":
    sys.exit(main())
