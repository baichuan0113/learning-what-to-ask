"""Job A -- roll the Stage-1 teachers over a frozen Episode Bank split and
write Master Traces (plan sections 9-16).

    MTP_OFFLINE=1 python generate_master_traces.py \
        --bank data/circuit_decoding/episode_bank_main --split train \
        --teacher elbo_eig --replicate 0 --workers 8 \
        --out data/circuit_decoding/master_traces/train/elbo_eig.jsonl

Restartability (section 14): rows are processed in contiguous chunks; each
chunk is written by the parent process as one atomic part file under
``<out>.parts/``.  ``--resume`` skips complete parts; ``--shard-id/--num-shards``
lets several jobs own disjoint chunks; ``--merge-only`` just assembles the
final file (deterministic row order) once every part exists.  Workers never
write.  ``torch.set_num_threads(1)`` in every worker (Stage-1 convention).
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from multiprocessing import Pool
from typing import List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from master_trace_schema import (SEED_STRIDE, TEACHER_MODEL_MAP, TEACHERS,  # noqa: E402
                                 bank_info, build_trace_record, load_raw_bank_split,
                                 read_jsonl, write_jsonl_atomic)

DEFAULT_BANK = os.path.join(HERE, "data", "circuit_decoding", "episode_bank_main")


def _init_worker():
    import torch
    torch.set_num_threads(1)


def rollout_one(job):
    """(row_idx, raw_ep, split, bank, teacher, replicate) -> Master Trace record."""
    row_idx, raw_ep, split, bank, teacher, replicate = job
    import torch
    torch.set_num_threads(1)
    from bank_adapter import to_stage1_episode
    from circuit_validation import run_episode
    ep = to_stage1_episode(raw_ep, row_idx)
    seed = SEED_STRIDE * row_idx + replicate            # Stage-1 convention (section 12)
    t0 = time.time()
    traj = run_episode(ep, TEACHER_MODEL_MAP[teacher], seed=seed, capture_maps=True)
    return build_trace_record(raw_ep, row_idx, split, bank, teacher, replicate, seed,
                              traj, time.time() - t0)


def rollout_rows(raw_rows: List[dict], split: str, bank: dict, teacher: str,
                 replicate: int, workers: int = 1, row_indices: Optional[List[int]] = None,
                 pool=None) -> List[dict]:
    """In-order records for the given rows (used by tests and the smoke test)."""
    idx = list(range(len(raw_rows))) if row_indices is None else list(row_indices)
    jobs = [(i, raw_rows[i], split, bank, teacher, replicate) for i in idx]
    if workers <= 1 and pool is None:
        return [rollout_one(j) for j in jobs]
    if pool is not None:
        return list(pool.imap(rollout_one, jobs, chunksize=1))
    with Pool(workers, initializer=_init_worker) as p:
        return list(p.imap(rollout_one, jobs, chunksize=1))


def part_path(parts_dir: str, start: int, end: int) -> str:
    return os.path.join(parts_dir, f"part_{start:06d}_{end:06d}.jsonl")


def part_complete(path: str, expected: int) -> bool:
    if not os.path.exists(path):
        return False
    try:
        return len(read_jsonl(path)) == expected
    except Exception:
        return False


def merge_parts(parts_dir: str, chunks, out: str, n_rows: int, teacher: str,
                replicate: int) -> int:
    records: List[dict] = []
    for start, end in chunks:
        p = part_path(parts_dir, start, end)
        recs = read_jsonl(p)
        assert len(recs) == end - start, f"incomplete part {p}"
        records.extend(recs)
    assert [r["row_idx"] for r in records] == list(range(n_rows)), "row order broken"
    assert all(r["teacher"] == teacher and r["replicate_id"] == replicate for r in records)
    return write_jsonl_atomic(out, records)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", default=DEFAULT_BANK)
    ap.add_argument("--split", default="train", choices=["train", "val", "synthetic_test"])
    ap.add_argument("--teacher", required=True, choices=TEACHERS)
    ap.add_argument("--replicate", type=int, default=0, help="tie-break replicate s (seed = 10000*row + s)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="only the first N rows (smoke test)")
    ap.add_argument("--chunk-size", type=int, default=64, dest="chunk_size")
    ap.add_argument("--shard-id", type=int, default=0, dest="shard_id")
    ap.add_argument("--num-shards", type=int, default=1, dest="num_shards")
    ap.add_argument("--resume", action="store_true", help="skip complete part files")
    ap.add_argument("--merge-only", action="store_true", dest="merge_only")
    args = ap.parse_args(argv)
    assert 0 <= args.shard_id < args.num_shards

    if not os.environ.get("MTP_OFFLINE"):
        print("[generate_master_traces] warning: MTP_OFFLINE is not set", file=sys.stderr)
    bank = bank_info(args.bank)
    raw = load_raw_bank_split(args.bank, args.split)
    if args.limit is not None:
        raw = raw[: args.limit]
    n = len(raw)
    chunks = [(s, min(s + args.chunk_size, n)) for s in range(0, n, args.chunk_size)]
    parts_dir = args.out + ".parts"
    os.makedirs(parts_dir, exist_ok=True)
    mine = [c for k, c in enumerate(chunks) if k % args.num_shards == args.shard_id]
    print(f"[{args.teacher}/{args.split}] bank={bank['bank_name']} ({bank['bank_manifest_hash'][:12]}) "
          f"rows={n} chunks={len(chunks)} shard={args.shard_id}/{args.num_shards} "
          f"mine={len(mine)} workers={args.workers} replicate={args.replicate}", flush=True)

    if not args.merge_only:
        todo = [c for c in mine if not (args.resume and part_complete(part_path(parts_dir, *c), c[1] - c[0]))]
        print(f"  parts to compute: {len(todo)} (skipped {len(mine) - len(todo)} complete)", flush=True)
        t0, done = time.time(), 0
        with Pool(max(1, args.workers), initializer=_init_worker) as pool:
            for start, end in todo:
                recs = rollout_rows(raw, args.split, bank, args.teacher, args.replicate,
                                    row_indices=range(start, end), pool=pool)
                write_jsonl_atomic(part_path(parts_dir, start, end), recs)   # parent = single writer
                done += end - start
                rate = done / max(time.time() - t0, 1e-9)
                print(f"  rows {start}-{end} done ({done} rows, {rate:.1f} rows/s)", flush=True)

    missing = [c for c in chunks if not part_complete(part_path(parts_dir, *c), c[1] - c[0])]
    if missing:
        print(f"  {len(missing)} part(s) still missing (other shards?) -- not merging", flush=True)
        return 0
    k = merge_parts(parts_dir, chunks, args.out, n, args.teacher, args.replicate)
    print(f"  merged {k} records -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
