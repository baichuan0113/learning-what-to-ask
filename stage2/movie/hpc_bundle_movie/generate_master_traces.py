"""Job A -- roll the Stage-1 teachers over a frozen Episode Bank split under the Stage-2
environment and write Master Traces (plan section 12).

    MTP_OFFLINE=1 python generate_master_traces.py \
        --bank data/movie_recommendation/episode_bank_main --split train --workers 32 \
        --traces-dir data/movie_recommendation/master_traces        # all four teachers, <traces_dir>/train/<teacher>.jsonl

Restartability (as circuit): contiguous chunks, one atomic part file per chunk under ``<out>.parts/``,
``--resume`` skips complete parts, ``--shard-id/--num-shards`` for several jobs, ``--merge-only`` assembles
the final file.  Workers never write.  ``torch.set_num_threads(1)`` in every worker.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing import Pool
from typing import List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from master_trace_schema import (ALL_SPLITS, SEED_STRIDE, TEACHERS, bank_info, build_trace_record,  # noqa: E402
                                 load_raw_bank_split, read_jsonl, write_jsonl_atomic)

DEFAULT_BANK = os.path.join(HERE, "data", "movie_recommendation", "episode_bank_main")


def _init_worker():
    import torch
    torch.set_num_threads(1)


def rollout_row(job):
    """(row_idx, raw_ep, split, bank, teachers, replicate, opts) -> {teacher: Master Trace record}.
    All teachers of one row run in the same worker so the reference posterior is built once."""
    row_idx, raw_ep, split, bank, teachers, replicate, opts = job
    import torch
    torch.set_num_threads(1)
    from movie_task import episode_from_row
    from particle_eig_diagnostics import ReferencePosterior
    from teacher_adapter import run_teacher_episode
    ep = episode_from_row(raw_ep, row_idx)
    seed = SEED_STRIDE * row_idx + replicate
    ref = None
    if opts["diagnostics"]:
        ref = ReferencePosterior(raw_ep["seen_movies_attribute_scores"], raw_ep["unseen_movies_attribute_scores"],
                                 n_particles=opts["diag_particles"], seed=opts["diag_seed"])
    out = {}
    for teacher in teachers:
        t0 = time.time()
        traj = run_teacher_episode(ep, teacher, seed=seed, user_model=opts["user_model"],
                                   no_preference_eps=opts["eps"], diagnostics=opts["diagnostics"],
                                   diag_particles=opts["diag_particles"], diag_seed=opts["diag_seed"], ref=ref)
        out[teacher] = build_trace_record(raw_ep, row_idx, split, bank, teacher, replicate, seed, traj, time.time() - t0)
    return out


DEFAULT_OPTS = {"user_model": "deterministic", "eps": 0.0, "diagnostics": True, "diag_particles": 200_000, "diag_seed": 0}


def rollout_rows(raw_rows: List[dict], split: str, bank: dict, teachers: List[str], replicate: int, workers: int = 1,
                 row_indices: Optional[List[int]] = None, pool=None, opts: Optional[dict] = None) -> dict:
    """{teacher: in-order records} for the given rows (used by tests, the smoke test and the driver)."""
    o = dict(DEFAULT_OPTS)
    if opts:
        o.update(opts)
    idx = list(range(len(raw_rows))) if row_indices is None else list(row_indices)
    jobs = [(i, raw_rows[i], split, bank, list(teachers), replicate, o) for i in idx]
    if workers <= 1 and pool is None:
        per_row = [rollout_row(j) for j in jobs]
    elif pool is not None:
        per_row = list(pool.imap(rollout_row, jobs, chunksize=1))
    else:
        with Pool(workers, initializer=_init_worker) as p:
            per_row = list(p.imap(rollout_row, jobs, chunksize=1))
    return {t: [r[t] for r in per_row] for t in teachers}


def part_path(parts_dir: str, teacher: str, start: int, end: int) -> str:
    return os.path.join(parts_dir, teacher, f"part_{start:06d}_{end:06d}.jsonl")


def part_complete(path: str, expected: int) -> bool:
    if not os.path.exists(path):
        return False
    try:
        return len(read_jsonl(path)) == expected
    except Exception:
        return False


def merge_parts(parts_dir: str, teacher: str, chunks, out: str, n_rows: int, replicate: int) -> int:
    records: List[dict] = []
    for start, end in chunks:
        p = part_path(parts_dir, teacher, start, end)
        recs = read_jsonl(p)
        assert len(recs) == end - start, f"incomplete part {p}"
        records.extend(recs)
    assert [r["row_idx"] for r in records] == list(range(n_rows)), "row order broken"
    assert all(r["teacher"] == teacher and r["replicate_id"] == replicate for r in records)
    return write_jsonl_atomic(out, records)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", default=DEFAULT_BANK)
    ap.add_argument("--split", default="train", choices=ALL_SPLITS)
    ap.add_argument("--teachers", default=",".join(TEACHERS), help="comma list; all four by default (one worker per row)")
    ap.add_argument("--replicate", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--traces-dir", required=True, dest="traces_dir", help="output <traces_dir>/<split>/<teacher>.jsonl")
    ap.add_argument("--limit", type=int, default=None, help="only the first N rows (smoke test)")
    ap.add_argument("--chunk-size", type=int, default=32, dest="chunk_size")
    ap.add_argument("--shard-id", type=int, default=0, dest="shard_id")
    ap.add_argument("--num-shards", type=int, default=1, dest="num_shards")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--merge-only", action="store_true", dest="merge_only")
    ap.add_argument("--user-model", default="deterministic", choices=["deterministic", "bradley_terry"], dest="user_model")
    ap.add_argument("--no-preference-eps", type=float, default=0.0, dest="eps")
    ap.add_argument("--no-diagnostics", action="store_true", dest="no_diag")
    ap.add_argument("--diag-particles", type=int, default=200_000, dest="diag_particles")
    args = ap.parse_args(argv)
    assert 0 <= args.shard_id < args.num_shards
    teachers = args.teachers.split(",")
    assert all(t in TEACHERS for t in teachers), teachers
    if not os.environ.get("MTP_OFFLINE"):
        print("[generate_master_traces] warning: MTP_OFFLINE is not set", file=sys.stderr)
    opts = {"user_model": args.user_model, "eps": args.eps, "diagnostics": not args.no_diag,
            "diag_particles": args.diag_particles, "diag_seed": 0}
    bank = bank_info(args.bank)
    raw = load_raw_bank_split(args.bank, args.split)
    if args.limit is not None:
        raw = raw[: args.limit]
    n = len(raw)
    chunks = [(s, min(s + args.chunk_size, n)) for s in range(0, n, args.chunk_size)]
    split_dir = os.path.join(args.traces_dir, args.split)
    parts_dir = os.path.join(split_dir, "parts")
    for t in teachers:
        os.makedirs(os.path.join(parts_dir, t), exist_ok=True)
    mine = [c for k, c in enumerate(chunks) if k % args.num_shards == args.shard_id]
    print(f"[{args.split}] bank={bank['bank_name']} ({bank['bank_manifest_hash'][:12]}) rows={n} chunks={len(chunks)} "
          f"shard={args.shard_id}/{args.num_shards} mine={len(mine)} workers={args.workers} teachers={teachers} "
          f"replicate={args.replicate} user_model={args.user_model} diagnostics={not args.no_diag}", flush=True)

    def chunk_done(c):
        return all(part_complete(part_path(parts_dir, t, *c), c[1] - c[0]) for t in teachers)

    if not args.merge_only:
        todo = [c for c in mine if not (args.resume and chunk_done(c))]
        print(f"  chunks to compute: {len(todo)} (skipped {len(mine) - len(todo)} complete)", flush=True)
        t0, done = time.time(), 0
        with Pool(max(1, args.workers), initializer=_init_worker) as pool:
            for start, end in todo:
                recs = rollout_rows(raw, args.split, bank, teachers, args.replicate,
                                    row_indices=range(start, end), pool=pool, opts=opts)
                for t in teachers:
                    write_jsonl_atomic(part_path(parts_dir, t, start, end), recs[t])   # parent = single writer
                done += end - start
                rate = done / max(time.time() - t0, 1e-9)
                eta = (n - done) / max(rate, 1e-9) / 60
                print(f"  rows {start}-{end} done ({done}/{n} rows, {rate:.2f} rows/s, ~{eta:.0f} min left)", flush=True)
    missing = [c for c in chunks if not chunk_done(c)]
    if missing:
        print(f"  {len(missing)} chunk(s) still missing (other shards?) -- not merging", flush=True)
        return 0
    for t in teachers:
        k = merge_parts(parts_dir, t, chunks, os.path.join(split_dir, f"{t}.jsonl"), n, args.replicate)
        print(f"  merged {k} records -> {os.path.join(split_dir, t + '.jsonl')}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
