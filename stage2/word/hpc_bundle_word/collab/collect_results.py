"""Copy everything the user needs back into results_to_send/<job>/ and pack one tarball (no model checkpoints; adapters optional).

    python collab/collect_results.py --job job1 --eval outputs/stage2_word/eval_job1_official100_elbo_eig_seed0 [--eval ...] \
        --training outputs/stage2_word/elbo_eig_llama31_8b_lora_seed0 [--training ...] [--with-adapters]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
RESULTS = os.path.join(BUNDLE, "results_to_send")


def resolve(p):
    return p if os.path.isabs(p) else os.path.join(BUNDLE, p)


def copy_tree(src, dst, ignore=None):
    if os.path.isdir(src):
        shutil.copytree(src, dst, dirs_exist_ok=True, ignore=ignore)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--eval", action="append", default=[])
    ap.add_argument("--training", action="append", default=[])
    ap.add_argument("--with-adapters", action="store_true", dest="with_adapters")
    args = ap.parse_args(argv)
    dst = os.path.join(RESULTS, args.job)
    os.makedirs(dst, exist_ok=True)
    summary = {"job": args.job, "collected_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "hostname": os.uname().nodename,
               "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "evaluations": {}, "trainings": {}}
    for e in args.eval:
        src = resolve(e)
        name = os.path.basename(os.path.normpath(src))
        copy_tree(src, os.path.join(dst, "evaluation", name))
        for fn in ("overall_results.json",):
            p = os.path.join(src, fn)
            if os.path.exists(p):
                o = json.load(open(p))
                summary["evaluations"][name] = {c: {"mean_attempts": v["overall"]["mean_attempts"], "success_at_3": v["overall"]["success_at"]["3"],
                                                    "success_at_5": v["overall"]["success_at"]["5"], "invalid": v["overall"]["invalid_attempt_rate"],
                                                    "candidates_equal_exact": v["overall"]["candidates_equal_exact_rate"]} for c, v in o["conditions"].items()}
    for t in args.training:
        src = resolve(t)
        name = os.path.basename(os.path.normpath(src))
        d = os.path.join(dst, "training", name)
        os.makedirs(d, exist_ok=True)
        for fn in ("training_report.md", "metrics.json", "smoke_test.json", "config.yaml", "environment.txt", "adapter_final_sha256.txt", "frozen_input_hashes.json"):
            if os.path.exists(os.path.join(src, fn)):
                shutil.copy2(os.path.join(src, fn), d)
        copy_tree(os.path.join(src, "logs"), os.path.join(d, "logs"))
        if args.with_adapters:
            copy_tree(os.path.join(src, "adapter_final"), os.path.join(d, "adapter_final"))
            copy_tree(os.path.join(src, "tokenizer"), os.path.join(d, "tokenizer"))
        m = os.path.join(src, "metrics.json")
        if os.path.exists(m):
            mm = json.load(open(m))
            summary["trainings"][name] = {"best_eval_loss": mm.get("best_metric"), "runtime_min": (mm.get("training_runtime_s") or 0) / 60,
                                          "train_rows": mm.get("train_rows")}
    # data-side reports, preflights, logs, manifest
    for rel in ("docs", "logs", "run_manifest.json", "data/word_guess_stage2/frozen", "data/word_guess_stage2/word_pool/report.md",
                "data/word_guess_stage2/episode_bank_main/report.md", "data/word_guess_stage2/episode_bank_main/manifest.json",
                "data/word_guess_stage2/master_traces/report.md", "data/word_guess_stage2/master_traces/qc.json",
                "data/word_guess_stage2/sft/word_sft_v1/report.md", "data/word_guess_stage2/sft/word_sft_v1/qc.json",
                "evaluation/official/docs", "training"):
        src = os.path.join(BUNDLE, rel)
        if os.path.isdir(src):
            copy_tree(src, os.path.join(dst, "bundle_state", rel), ignore=shutil.ignore_patterns("__pycache__", "*.py", "tests", "configs"))
        elif os.path.exists(src):
            os.makedirs(os.path.dirname(os.path.join(dst, "bundle_state", rel)), exist_ok=True)
            shutil.copy2(src, os.path.join(dst, "bundle_state", rel))
    for g in glob.glob(os.path.join(BUNDLE, "training", "*_preflight_report.*")):
        os.makedirs(os.path.join(dst, "bundle_state", "training"), exist_ok=True)
        shutil.copy2(g, os.path.join(dst, "bundle_state", "training"))
    try:
        summary["pip_freeze"] = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True, stderr=subprocess.DEVNULL)
    except Exception:  # noqa: BLE001
        pass
    json.dump(summary, open(os.path.join(dst, "SUMMARY.json"), "w"), indent=1)
    L = [f"# {args.job} results (collected {summary['collected_utc']} on {summary['hostname']}, Slurm {summary['slurm_job_id']})", ""]
    for name, conds in summary["evaluations"].items():
        L += [f"## {name}", "", "| condition | mean attempts | Success@3 | Success@5 | invalid rate | candidates == exact |", "|---|---:|---:|---:|---:|---:|"]
        for c, v in conds.items():
            L.append(f"| {c} | {v['mean_attempts']:.3f} | {v['success_at_3']:.3f} | {v['success_at_5']:.3f} | {v['invalid']:.3f} | {v['candidates_equal_exact']:.3f} |")
        L.append("")
    for name, v in summary["trainings"].items():
        L.append(f"- training {name}: best eval loss {v['best_eval_loss']}, {v['runtime_min']:.1f} min, {v['train_rows']} rows")
    open(os.path.join(dst, "SUMMARY.md"), "w").write("\n".join(L) + "\n")
    tar = os.path.join(RESULTS, f"{args.job}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.tar.gz")
    with tarfile.open(tar, "w:gz") as tf:
        tf.add(dst, arcname=args.job)
    print("\n".join(L))
    print(f"\nRESULTS COLLECTED: {dst}\nSEND THIS FILE BACK: {tar} ({os.path.getsize(tar) / 2**20:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
