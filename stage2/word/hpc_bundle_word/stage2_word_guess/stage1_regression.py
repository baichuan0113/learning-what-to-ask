"""Hard rule 4: the Stage-2 teacher adapter must replay the Stage-1 official-400 results exactly.

    python stage2_word_guess/stage1_regression.py [--limit 10] [--workers 16] [--report docs/stage2_word_stage1_regression.md]

For every teacher the official rows (seed 0) are rolled out through teacher_adapter.rollout and the guess sequences are
compared with results/word_guess/<method>/episodes.jsonl (Stage-1 run 528663).  Any difference = STOP (exit 1).
The official rows are used here ONLY to check the port; they are never written into any Stage-2 artefact.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from typing import Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from common import BUNDLE, OFFICIAL_MANIFEST, STAGE1_RESULTS_DIR, TEACHERS, write_json_atomic, write_text_atomic  # noqa: E402
from teacher_adapter import TEACHER_CONFIG, guess_sequence, rollout  # noqa: E402

REFERENCE_SEED = 0


def load_reference(method: str, seed: int = REFERENCE_SEED) -> Dict[int, dict]:
    path = os.path.join(STAGE1_RESULTS_DIR, method, "episodes.jsonl")
    ref = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r["method"] == method and r["seed"] == seed:
                    ref[r["episode_id"]] = r
    if not ref:
        raise RuntimeError(f"no Stage-1 reference records for {method} seed {seed} in {path}")
    return ref


def _worker(job):
    row, method = job
    import torch
    torch.set_num_threads(1)
    tr = rollout(row["wordle_vocab"], row["secret_word"], method, int(row["episode_id"]), REFERENCE_SEED, TEACHER_CONFIG)
    return row["episode_id"], guess_sequence(tr), tr["attempts"]


def run(limit=None, workers: int = 8) -> dict:
    with open(OFFICIAL_MANIFEST) as f:
        rows = json.load(f)["rows"]
    rows = rows if limit is None else rows[:limit]
    out = {"n_rows": len(rows), "seed": REFERENCE_SEED, "teachers": {}, "all_exact": True}
    for method in TEACHERS:
        ref = load_reference(method)
        t0 = time.time()
        with Pool(workers) as pool:
            res = pool.map(_worker, [(r, method) for r in rows], chunksize=4)
        mism = []
        for eid, seq, att in res:
            rseq = [t["guess"] for t in ref[eid]["turns"]]
            if seq != rseq or att != ref[eid]["attempts"]:
                mism.append({"episode_id": eid, "stage2": seq, "stage1": rseq})
        out["teachers"][method] = {"n": len(res), "n_mismatch": len(mism), "exact": not mism, "mismatches": mism[:10],
                                   "mean_attempts_stage2": sum(a for _, _, a in res) / len(res),
                                   "mean_attempts_stage1": sum(ref[eid]["attempts"] for eid, _, _ in res) / len(res),
                                   "wall_time_s": time.time() - t0}
        out["all_exact"] &= not mism
        print(f"[regression] {method}: {len(res)} rows, {len(mism)} mismatches, {time.time() - t0:.0f}s", flush=True)
    return out


def report_text(o: dict) -> str:
    L = [f"# Stage-1 regression of the Stage-2 teacher adapter ({o['n_rows']} official rows, seed {o['seed']})", "",
         "| teacher | rows | mismatching guess sequences | mean attempts Stage 2 | mean attempts Stage 1 |", "|---|---:|---:|---:|---:|"]
    for m, r in o["teachers"].items():
        L.append(f"| {m} | {r['n']} | {r['n_mismatch']} | {r['mean_attempts_stage2']:.3f} | {r['mean_attempts_stage1']:.3f} |")
    L += ["", "REGRESSION PASS: all guess sequences identical to Stage 1." if o["all_exact"] else "REGRESSION FAIL: see mismatches in the JSON report.", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--report", default=os.path.join(BUNDLE, "docs", "stage2_word_stage1_regression.md"))
    args = ap.parse_args(argv)
    o = run(args.limit, args.workers)
    write_json_atomic(os.path.splitext(args.report)[0] + ".json", o)
    write_text_atomic(args.report, report_text(o))
    print(report_text(o))
    return 0 if o["all_exact"] else 1


if __name__ == "__main__":
    sys.exit(main())
