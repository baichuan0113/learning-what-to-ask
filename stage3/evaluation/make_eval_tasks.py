"""Task list (JSON for stage3/scripts/run_tasks.py) for a Stage-3 evaluation config of ONE task, and the runtime projection
that decides whether the full run fits the job's wall limit (movie M-E2 worker pattern).

    python stage3/evaluation/make_eval_tasks.py --task circuit|movie|word --config <yaml> --phase smoke|full --n-gpu N --out tasks.json
    python stage3/evaluation/make_eval_tasks.py --task ... --config <yaml> --project --n-gpu N --elapsed-s S --wall-limit-s L [--safety 0.9]

Shards: the movie and word evaluators accept --shard k/n (rows independent, per-episode resumable, finalize afterwards); the
circuit evaluator runs a condition on one GPU (300 rows).  GPUs are split evenly over the conditions still to do, students
first, remainder to the first conditions; conditions with metrics.json are skipped."""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import yaml

STAGE2 = "/path/to/REPO_ROOT/stage2"
TASKS = {"circuit": {"bundle": f"{STAGE2}/circuit/hpc_bundle", "evaluator": "evaluation/evaluate_official_circuit.py", "shards": False},
         "movie": {"bundle": f"{STAGE2}/movie/hpc_bundle_movie", "evaluator": "evaluation/official_v2/evaluate_official_movie.py", "shards": True},
         "word": {"bundle": f"{STAGE2}/word/hpc_bundle_word", "evaluator": "evaluation/official/evaluate_official_word.py", "shards": True}}
PY = os.environ.get("PY", sys.executable)


def load(config):
    return yaml.safe_load(open(config))


def n_rows(task, cfg):
    return 300 if task == "circuit" else int(cfg["expected_rows"])


def todo_conditions(cfg, out):
    return [c for c in cfg["conditions"] if not os.path.exists(os.path.join(out, c, "metrics.json"))]


def allocation(task, conds, students, n_gpu):
    """{condition: n_shards}; students first; even split of the GPUs, remainder to the first conditions."""
    if not TASKS[task]["shards"] or not conds:
        return {c: 1 for c in conds}
    order = [c for c in conds if c in students] + [c for c in conds if c not in students]
    base = max(1, int(n_gpu) // len(order))
    extra = max(0, int(n_gpu) - base * len(order))
    return {c: base + (1 if i < extra else 0) for i, c in enumerate(order)}


def eval_tasks(task, config, phase, n_gpu):
    cfg = load(config)
    out = cfg["output_dir"]
    bundle, ev = TASKS[task]["bundle"], TASKS[task]["evaluator"]
    cmd = f"cd {bundle}; {PY} {ev} --config {config}"
    tasks = []
    if phase == "smoke":
        for c in cfg["conditions"]:
            if os.path.exists(os.path.join(out, "smoke", c, "smoke_report.json")):
                print(f"[make_eval_tasks] {c}: smoke report exists -> skip", flush=True)
                continue
            tasks.append({"name": f"smoke:{c}", "cmd": f"{cmd} --condition {c} --mode smoke", "gpus": 1, "log": os.path.join(out, "logs", f"smoke_{c}.log")})
        return tasks
    students = set(cfg.get("students") or {})
    conds = todo_conditions(cfg, out)
    for c in cfg["conditions"]:
        if c not in conds:
            print(f"[make_eval_tasks] {c}: already complete -> skip", flush=True)
    alloc = allocation(task, conds, students, n_gpu)
    for c, n in alloc.items():
        for k in range(n):
            shard = f" --shard {k}/{n}" if n > 1 else ""
            suffix = f"_shard{k}" if n > 1 else ""
            tasks.append({"name": f"full:{c}{suffix}", "cmd": f"{cmd} --condition {c} --mode full{shard}", "gpus": 1,
                          "log": os.path.join(out, "logs", f"full_{c}{suffix}.log")})
    return tasks


def project(task, config, n_gpu, elapsed_s, wall_limit_s, safety, strict=False):
    """Per condition: smoke seconds/episode x remaining rows / shards; the conditions run in parallel -> the max must fit."""
    cfg = load(config)
    out = cfg["output_dir"]
    students = set(cfg.get("students") or {})
    conds = todo_conditions(cfg, out)
    alloc = allocation(task, conds, students, n_gpu)
    rows = n_rows(task, cfg)
    remaining = float(wall_limit_s) - float(elapsed_s) - 900.0
    worst = 0.0
    for c in conds:
        rep = os.path.join(out, "smoke", c, "smoke_report.json")
        if not os.path.exists(rep):
            print(f"STOP: no smoke report for {c} ({rep})")
            return 5
        rate = float(json.load(open(rep))["seconds_per_episode"])
        done = len(glob.glob(os.path.join(out, c, "episodes", "row_*.json")))
        need = rate * max(0, rows - done) / alloc[c]
        worst = max(worst, need)
        print(f"  {c}: {rate:.1f} s/episode (smoke), {done}/{rows} done, {alloc[c]} shard(s) -> {need / 3600:.2f} h", flush=True)
    print(f"  longest condition {worst / 3600:.2f} h; {remaining / 3600:.2f} h remain (limit {wall_limit_s / 3600:.1f} h, elapsed {elapsed_s / 3600:.2f} h, safety {safety})")
    if worst > safety * remaining:
        if strict:
            print("STOP: projected runtime exceeds the wall limit -- resubmit the same script (per-episode resumable) or reduce the budget")
            return 6
        print("WARNING: projected runtime exceeds the wall limit; the run is per-episode resumable -> running anyway, resubmit the same "
              "wrapper after the TIMEOUT to finish the remaining rows")
        return 0
    print("  projection OK")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(TASKS))
    ap.add_argument("--config", required=True)
    ap.add_argument("--phase", default="full", choices=["smoke", "full"])
    ap.add_argument("--n-gpu", type=int, default=1, dest="n_gpu")
    ap.add_argument("--out", default=None)
    ap.add_argument("--project", action="store_true")
    ap.add_argument("--elapsed-s", type=float, default=0.0, dest="elapsed_s")
    ap.add_argument("--wall-limit-s", type=float, default=0.0, dest="wall_limit_s")
    ap.add_argument("--safety", type=float, default=0.9)
    ap.add_argument("--strict", action="store_true", help="exit 6 when the projection exceeds the wall limit (default: warn and continue)")
    args = ap.parse_args(argv)
    args.config = os.path.abspath(args.config)
    if args.project:
        return project(args.task, args.config, args.n_gpu, args.elapsed_s, args.wall_limit_s, args.safety, args.strict)
    tasks = eval_tasks(args.task, args.config, args.phase, args.n_gpu)
    if not args.out:
        raise SystemExit("--out required")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(tasks, open(args.out, "w"), indent=1)
    print(f"[make_eval_tasks] {len(tasks)} tasks -> {args.out}: {[t['name'] for t in tasks]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
