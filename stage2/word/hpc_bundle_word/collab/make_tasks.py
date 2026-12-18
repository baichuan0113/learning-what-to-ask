"""Emit the task list (JSON for collab/run_tasks.py) for the collaborator jobs from the current bundle state.

    python collab/make_tasks.py train  --configs a.yaml b.yaml ... --out tasks.json     # skips adapters that already exist
    python collab/make_tasks.py eval   --config <eval yaml> --phase smoke|full --n-gpu N --out tasks.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
PY = os.environ.get("WORD_PYTHON", sys.executable)
JOB = os.environ.get("SLURM_JOB_ID", "nojob")


def train_tasks(configs):
    tasks = []
    for i, c in enumerate(configs):
        cfg = yaml.safe_load(open(os.path.join(BUNDLE, c)))
        out = os.path.join(BUNDLE, cfg["output_dir"])
        name = os.path.basename(out)
        if os.path.exists(os.path.join(out, "training_report.md")) and "TRAINING COMPLETE" in open(os.path.join(out, "training_report.md")).read():
            print(f"[make_tasks] {name}: adapter already trained -> skip", flush=True)
            continue
        port = 29511 + i
        cmd = (f"set -e; cd {BUNDLE}; {PY} training/validate_training_setup.py --config {c} --report logs/train_preflight_{name}_{JOB}.md && "
               f"{PY} -m torch.distributed.run --rdzv-backend=c10d --rdzv-endpoint=localhost:{port} --nproc_per_node=2 training/train_sft.py --config {c} && "
               f"CUDA_VISIBLE_DEVICES=${{CUDA_VISIBLE_DEVICES%%,*}} {PY} training/post_train_checks.py --config {c} && "
               f"{PY} training/write_training_report.py --config {c} && "
               f"sha256sum {out}/adapter_final/adapter_model.safetensors {out}/adapter_final/adapter_config.json > {out}/adapter_final_sha256.txt && "
               f"grep -q 'TRAINING COMPLETE' {out}/training_report.md")
        tasks.append({"name": f"train:{name}", "cmd": cmd, "gpus": 2, "log": os.path.join(BUNDLE, "logs", f"train_{name}_{JOB}.log")})
    return tasks


def eval_tasks(config, phase, n_gpu):
    cfg = yaml.safe_load(open(os.path.join(BUNDLE, config)))
    out = os.path.join(BUNDLE, cfg["output_dir"])
    conds = list(cfg["conditions"])
    ev = f"{PY} evaluation/official/evaluate_official_word.py --config {config}"
    tasks = []
    if phase == "smoke":
        for c in conds:
            tasks.append({"name": f"smoke:{c}", "cmd": f"cd {BUNDLE}; {ev} --condition {c} --mode smoke", "gpus": 1,
                          "log": os.path.join(out, "logs", f"smoke_{c}.log")})
        return tasks
    students = cfg.get("students") or {}
    todo = [c for c in conds if not os.path.exists(os.path.join(out, c, "metrics.json"))]
    n_students_todo = sum(1 for c in todo if c in students)
    # students first so that their long shards start immediately and the short base shards back-fill the remaining GPUs
    for c in [c for c in conds if c in students] + [c for c in conds if c not in students]:
        if c not in todo:
            print(f"[make_tasks] {c}: already complete -> skip", flush=True)
            continue
        base_like = c not in students
        # the base may use all 40 turns -> shard it over every GPU; students are sharded too (n_gpu // #students each, >= 1):
        # a v2 student generates ~84 s/episode, so 400 rows on one GPU would take ~9.3 h per phase (2026-09-15 change,
        # scheduling only -- rows are independent and the evaluator resumes/finalizes shards; job 1 ran its student in shards)
        n_shards = max(1, int(n_gpu)) if base_like else max(1, int(n_gpu) // max(1, n_students_todo))
        for k in range(n_shards):
            shard = f" --shard {k}/{n_shards}" if n_shards > 1 else ""
            tasks.append({"name": f"full:{c}" + (f":shard{k}" if n_shards > 1 else ""), "cmd": f"cd {BUNDLE}; {ev} --condition {c} --mode full{shard}",
                          "gpus": 1, "log": os.path.join(out, "logs", f"full_{c}" + (f"_shard{k}" if n_shards > 1 else "") + ".log")})
    return tasks


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["train", "eval"])
    ap.add_argument("--configs", nargs="*", default=[])
    ap.add_argument("--config", default=None)
    ap.add_argument("--phase", default="full", choices=["smoke", "full"])
    ap.add_argument("--n-gpu", type=int, default=1, dest="n_gpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    tasks = train_tasks(args.configs) if args.kind == "train" else eval_tasks(args.config, args.phase, args.n_gpu)
    json.dump(tasks, open(args.out, "w"), indent=1)
    print(f"[make_tasks] {len(tasks)} tasks -> {args.out}: {[t['name'] for t in tasks]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
