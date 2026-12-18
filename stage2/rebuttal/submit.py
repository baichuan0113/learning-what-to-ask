#!/usr/bin/env python
"""Submit the rebuttal jobs of one bundle in dependency order and record the job ids.

    python stage2/rebuttal/submit.py --bundle circuit [--backbone qwen3_8b llama31_8b] [--dry-run] [--only train|eval]

Reads stage2/rebuttal/plan_<bundle>.yaml (written by make_configs.py): one training job per generated config (2 GPUs), then one
evaluation job per backbone (8 GPUs) with --dependency=afterok on that backbone's trainings.  Appends every submission to
stage2/rebuttal/jobs.json.  Shard allocation for the evaluation job: the belief-scratchpad conditions get the GPUs, the cheap
action-only / base conditions one shard each (the per-episode costs differ by an order of magnitude).
"""
from __future__ import annotations

import argparse
import datetime
import glob
import json
import os
import subprocess
import sys

import yaml

ROOT = "/path/to/REPO_ROOT/stage2"
REB = os.path.join(ROOT, "rebuttal")
JOBS = os.path.join(REB, "jobs.json")

SCRIPTS = {
    "circuit": {"train": os.path.join(REB, "scripts", "rebuttal_train_circuit.sbatch"), "eval": os.path.join(REB, "scripts", "rebuttal_eval_circuit.sbatch"),
                "bundle": os.path.join(ROOT, "circuit", "hpc_bundle"), "train_time": {"v1": "03:00:00", "v2": "08:00:00"}},
    "movie": {"train": os.path.join(REB, "scripts", "rebuttal_train_movie.sbatch"), "eval": os.path.join(REB, "scripts", "rebuttal_eval_movie.sbatch"),
              "bundle": os.path.join(ROOT, "movie", "hpc_bundle_movie"), "train_time": {"v1": "06:00:00", "v2": "10:00:00"}},
    "word": {"train": os.path.join(REB, "scripts", "rebuttal_train_word.sbatch"), "eval": os.path.join(REB, "scripts", "rebuttal_eval_word.sbatch"),
             "bundle": os.path.join(ROOT, "word", "hpc_bundle_word"), "train_time": {"v1": "03:00:00", "v2": "04:00:00"}},
}


def generated_scripts():
    p = os.path.join(REB, "scripts_movie.yaml")
    return yaml.safe_load(open(p)) if os.path.exists(p) else {}


def sbatch(args, dry, env=None):
    """env: extra variables for the job.  They are passed through the PROCESS environment (picked up by --export=ALL), never inside
    the --export list: Slurm splits that list on commas, so a value such as SHARDS=a:6,b:1,c:1 was cut to 'a:6' (2026-11-10 bug:
    only the first condition of every evaluation ran)."""
    cmd = ["sbatch", "--parsable"] + args
    print("  $ " + " ".join(f"{k}={v}" for k, v in (env or {}).items()) + (" " if env else "") + " ".join(cmd))
    if dry:
        return "DRY"
    out = subprocess.check_output(cmd, text=True, env={**os.environ, **(env or {})}).strip()
    return out.split(";")[0]


def record(entry):
    log = json.load(open(JOBS)) if os.path.exists(JOBS) else []
    log.append(entry)
    with open(JOBS, "w") as f:
        json.dump(log, f, indent=1)


# approximate cost per row by protocol (minutes on one GPU, from the 2026-11-10 runs): circuit v2 ~5-6.5, v1 ~1; word v2 1.5
# (paper run: 400 rows in 10 h), action-only 0.85, base 0.6; movie v2 ~1.6 (4 shards x 50 rows in 80 min)
COST = {"circuit": {"v2": 5.0, "v1": 1.0}, "word": {"v2": 1.5, "v1": 1.0}, "movie": {"v2": 1.6, "v1": 0.5}}


def remaining_rows(E):
    """rows still to run per condition: 0 if finalized (metrics.json), else expected_rows - episodes on disk (resume)."""
    cfg = yaml.safe_load(open(E["config"]))
    n = int(cfg["expected_rows"])
    out = {}
    for c in E["conditions"]:
        d = os.path.join(E["output_dir"], c)
        if os.path.exists(os.path.join(d, "metrics.json")):
            out[c] = 0
        else:
            out[c] = max(0, n - len(glob.glob(os.path.join(d, "episodes", "*.json"))))
    return out


def shards_for(conditions, protocols, n_gpu=8, bundle=None, remaining=None):
    """SHARDS spec 'cond:n,...' summing to n_gpu over the conditions that still have rows to run (2026-11-10: conditions that are
    finalized or have every episode on disk get no shard; the sbatch finalize step covers them).  GPUs go greedily to the
    condition with the most remaining work per GPU (remaining rows x COST of its protocol)."""
    rem = dict(remaining or {})
    todo = [c for c in conditions if rem.get(c, 1) > 0]
    if not todo:
        return ""
    assert n_gpu >= len(todo), f"{n_gpu} GPUs for {len(todo)} conditions"
    work = {c: rem.get(c, 100) * COST.get(bundle, {}).get(protocols.get(c, "v1"), 1.0) for c in todo}
    alloc = {c: 1 for c in todo}
    for _ in range(n_gpu - len(todo)):
        c = max(todo, key=lambda c: work[c] / alloc[c])
        alloc[c] += 1
    return ",".join(f"{c}:{alloc[c]}" for c in todo)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True, choices=sorted(SCRIPTS))
    ap.add_argument("--backbone", nargs="+", default=None)
    ap.add_argument("--only", choices=["train", "eval"], default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--after", default=None, help="--only eval: submit with --dependency=afterany:<job ids> (resume right after a running evaluation ends)")
    ap.add_argument("--gpus", type=int, default=8, help="GPUs per evaluation job (circuit/word scripts; overrides the script's --gres/--cpus/--mem; SHARDS sum to it)")
    args = ap.parse_args(argv)
    S = SCRIPTS[args.bundle]
    plan = yaml.safe_load(open(os.path.join(REB, f"plan_{args.bundle}.yaml")))
    stamp = datetime.datetime.now().isoformat(timespec="seconds")
    for bb, P in plan.items():
        if args.backbone and bb not in args.backbone:
            continue
        train_ids = []
        if args.only != "eval":
            for t in P["trainings"]:
                if os.path.exists(os.path.join(t["output_dir"], "training_report.md")) and "TRAINING COMPLETE" in open(os.path.join(t["output_dir"], "training_report.md")).read():
                    print(f"  {t['experiment_name']}: already trained, skipping")
                    continue
                rel = os.path.relpath(t["config"], S["bundle"])
                name = os.path.basename(t["config"]).replace(".yaml", "")
                gen = generated_scripts().get(t["config"])
                if gen:      # movie: concrete per-config script (its preflight checks the script text)
                    jid = sbatch([f"--time={S['train_time'][t['variant']]}", gen], args.dry_run)
                else:
                    jid = sbatch([f"--job-name=reb_train_{args.bundle}_{name}", f"--time={S['train_time'][t['variant']]}", "--export=ALL", S["train"]],
                                 args.dry_run, env={"CFG": rel, "VARIANT": t["variant"]})
                train_ids.append(jid)
                record({"stamp": stamp, "bundle": args.bundle, "backbone": bb, "kind": "train", "job_id": jid, "config": rel, "variant": t["variant"], "output_dir": t["output_dir"]})
                print(f"  -> {jid}")
        if args.only != "train" and P.get("eval"):
            E = P["eval"]
            rel = os.path.relpath(E["config"], S["bundle"])
            name = os.path.basename(E["config"]).replace(".yaml", "")
            remaining = remaining_rows(E)
            shards = shards_for(E["conditions"], E.get("protocols") or {}, n_gpu=args.gpus, bundle=args.bundle, remaining=remaining)
            res = [f"--gres=gpu:{args.gpus}", f"--cpus-per-task={4 * args.gpus}", f"--mem={32 * args.gpus}G"]
            dep = [f"--dependency=afterok:{':'.join(i for i in train_ids if i != 'DRY')}"] if [i for i in train_ids if i != "DRY"] else []
            if args.only == "eval" or not train_ids:
                # evaluation submitted alone: the preflight refuses pending adapters, so this is only meaningful after the trainings finished
                dep = [f"--dependency=afterany:{args.after}"] if args.after else []
            gen = generated_scripts().get(E["config"])
            if gen:
                shards = "(baked into the generated script)"
                jid = sbatch(dep + [gen], args.dry_run)
            else:
                if not shards:
                    print(f"  {name}: every condition finalized or complete on disk; nothing to submit")
                    continue
                jid = sbatch([f"--job-name=reb_eval_{args.bundle}_{name}", "--export=ALL"] + res + dep + [S["eval"]], args.dry_run, env={"CFG": rel, "SHARDS": shards})
            record({"stamp": stamp, "bundle": args.bundle, "backbone": bb, "kind": "eval", "job_id": jid, "config": rel, "shards": shards, "gpus": args.gpus,
                    "remaining_rows": remaining, "depends_on": train_ids, "output_dir": E["output_dir"]})
            print(f"  -> {jid} (gpus {args.gpus}; shards {shards}; remaining {remaining}; after {train_ids})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
