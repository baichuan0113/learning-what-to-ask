"""Post-hoc reference-posterior EIG diagnostics for the 70B Master Traces (plan section 13 / 16.3).

    python teacher_70b/diagnose_70b_traces.py --config teacher_70b/configs/llama31_70b_instruct_teacher.yaml --split train --workers 32
    python teacher_70b/diagnose_70b_traces.py --config ... --file data/movie_recommendation/master_traces_70b/smoke/train/llama31_70b_instruct.jsonl

Adds ``diagnostics`` (particle_eig_diagnostics.diagnose: 200 000 grid particles, seed 0,
tau 0.1 -- identical to the Bayesian traces) to every record that does not have it yet
and rewrites the file atomically.  Idempotent; never touches the teacher's outputs.  The
diagnostics are computed AFTER the episode from the recorded interactions, so nothing here
can influence generation.  CPU only (numpy); a spawn pool keeps it safe inside the vLLM process.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from typing import List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from common import load_config, log, trace_file  # noqa: E402
from master_trace_schema import DIAG_FIELDS, read_jsonl, write_jsonl_atomic  # noqa: E402


def _diag_job(job):
    k, seen_s, unseen_s, interactions, best_set, n_particles, seed, tau = job
    from particle_eig_diagnostics import diagnose
    return k, diagnose(seen_s, unseen_s, interactions, best_set, n_particles=n_particles, seed=seed, tau=tau)


def has_diagnostics(rec: dict, n_particles: int, seed: int, tau: float) -> bool:
    d = rec.get("diagnostics")
    if not isinstance(d, dict) or any(k not in d for k in DIAG_FIELDS):
        return False
    c = d.get("ref_config", {})
    return c.get("n_particles") == n_particles and c.get("seed") == seed and abs(float(c.get("tau", -1)) - tau) < 1e-12


def add_diagnostics(records: List[dict], n_particles: int, seed: int, tau: float, workers: int = 1,
                    force: bool = False, ctx: str = "spawn") -> int:
    todo = [k for k, r in enumerate(records) if force or not has_diagnostics(r, n_particles, seed, tau)]
    jobs = [(k, records[k]["seen_movies_attribute_scores"], records[k]["unseen_movies_attribute_scores"],
             records[k]["interactions"], records[k]["best_unseen_idx"], int(n_particles), int(seed), float(tau)) for k in todo]
    if not jobs:
        return 0
    if workers <= 1 or len(jobs) < 2:
        results = map(_diag_job, jobs)
        for k, d in results:
            records[k]["diagnostics"] = d
        return len(jobs)
    with mp.get_context(ctx).Pool(min(int(workers), len(jobs))) as pool:
        for k, d in pool.imap_unordered(_diag_job, jobs, chunksize=2):
            records[k]["diagnostics"] = d
    return len(jobs)


def diagnose_file(path: str, n_particles: int, seed: int, tau: float, workers: int, force: bool = False) -> int:
    recs = read_jsonl(path)
    t0 = time.time()
    n = add_diagnostics(recs, n_particles, seed, tau, workers=workers, force=force)
    if n:
        write_jsonl_atomic(path, recs)
    log(f"diagnostics: {n}/{len(recs)} records computed in {time.time() - t0:.0f} s -> {path}")
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", action="append", default=[], help="repeatable; default: every split of the config")
    ap.add_argument("--file", default=None, help="a trace file instead of --split")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--force", action="store_true", help="recompute even where diagnostics exist")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    d = cfg.get("diagnostics", {})
    n_particles, seed, tau = int(d.get("n_particles", 200_000)), int(d.get("seed", 0)), float(d.get("tau", 0.1))
    workers = args.workers or int(d.get("workers", 1))
    files = [args.file] if args.file else [trace_file(cfg, s) for s in (args.split or cfg["splits"])]
    for p in files:
        if not os.path.exists(p):
            log(f"STOP: {p} does not exist")
            return 2
        diagnose_file(p, n_particles, seed, tau, workers, args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
