"""Compile the v2 (belief-scratchpad) circuit SFT datasets from the FROZEN v1 master traces.

    MTP_OFFLINE=1 python compile_sft_dataset_v2.py --traces-dir data/circuit_decoding/master_traces \
        --out-dir data/circuit_decoding/sft/circuit_sft_v2 [--teachers elbo_eig,elbo_random,exact_bayes_eig] [--workers 8]

Nothing is regenerated: queries, answers and the teacher's final guess are the v1 ones (interactions[:18],
teacher_final_guess_at_18); the belief written before every action is the teacher's own posterior marginal vector,
replayed deterministically by belief_replay.py and verified against the recorded per-turn summaries (a record whose
replay does not verify is refused).  Per-row metadata records whether the final guess is consistent with the written
belief (guess bit = [marginal > 0.5] on every determined bit).
"""

from __future__ import annotations

import argparse
import datetime
import os
import sys
from typing import Dict

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from belief_replay import REPLAY_VERSION, replay_file  # noqa: E402
from master_trace_schema import (BENCHMARK_QUERY_BUDGET, SFT_SPLITS, TEACHERS, iter_jsonl, sha256_file,  # noqa: E402
                                 trace_path, write_json, write_jsonl_atomic)
from sft_format_v2 import (BELIEF_SOURCE, COMPILER_VERSION_V2, SFT_SCHEMA_VERSION_V2, build_messages_v2,  # noqa: E402
                           final_is_consistent, load_prompts_v2)


def compile_record_v2(tr: dict, beliefs: dict, prompts: dict) -> dict:
    b = BENCHMARK_QUERY_BUDGET
    assert tr["benchmark_query_budget"] == b and tr["diagnostic_turns"] >= b
    if not beliefs["checks"]["ok"]:
        raise ValueError(f"{tr['teacher']} / {tr['episode_id']}: belief replay does not verify: {beliefs['checks']}")
    interactions = tr["interactions"][:b]
    guess = tr["teacher_final_guess_at_18"]
    assert guess == tr["map_table_by_turn"][b]
    msgs = build_messages_v2(prompts, tr["components"], interactions, beliefs["marginals"][: b + 1], guess)
    cons = final_is_consistent(msgs[-1]["content"])
    return {"schema_version": SFT_SCHEMA_VERSION_V2, "compiler_version": COMPILER_VERSION_V2, "variant": "v2",
            "episode_id": tr["episode_id"], "row_idx": tr["row_idx"], "split": tr["split"], "teacher": tr["teacher"],
            "replicate_id": tr["replicate_id"], "bank_name": tr["bank_name"], "bank_manifest_hash": tr["bank_manifest_hash"],
            "prompt_template_sha256": prompts["template_sha256"], "query_budget": b,
            "final_target_source": "teacher_map_at_18", "belief_source": BELIEF_SOURCE, "belief_replay_version": REPLAY_VERSION,
            "beliefs_verified": True, "n_consistent_final": beliefs["n_consistent"][b],
            "guess_consistent_with_belief": bool(cons["consistent"]), "n_undetermined_bits_final": cons["n_undetermined"],
            "messages": msgs}


def compile_file(trace_file: str, out_file: str, teacher: str, prompts: dict, workers: int) -> Dict:
    beliefs = replay_file(trace_file, teacher, workers)
    n_cons = n_id = 0
    n = 0

    def gen():
        nonlocal n_cons, n_id, n
        for tr, bl in zip(iter_jsonl(trace_file), beliefs):
            assert bl["episode_id"] == tr["episode_id"]
            r = compile_record_v2(tr, bl, prompts)
            n += 1
            n_cons += bool(r["guess_consistent_with_belief"])
            n_id += int(r["n_consistent_final"] == 1)
            yield r
    rows = write_jsonl_atomic(out_file, gen())
    assert rows == len(beliefs)
    return {"source_trace": os.path.abspath(trace_file), "source_trace_sha256": sha256_file(trace_file),
            "out": os.path.abspath(out_file), "out_sha256": sha256_file(out_file), "rows": rows,
            "guess_consistent_rate": n_cons / max(rows, 1), "identified_at_18_rate": n_id / max(rows, 1)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traces-dir", required=True, dest="traces_dir")
    ap.add_argument("--out-dir", required=True, dest="out_dir")
    ap.add_argument("--teachers", default=",".join(TEACHERS))
    ap.add_argument("--splits", default=",".join(SFT_SPLITS))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="debug only: first N traces per file (never for a frozen dataset)")
    args = ap.parse_args(argv)
    splits = args.splits.split(",")
    assert all(s in SFT_SPLITS for s in splits), "SFT is compiled from train/val only (never synthetic_test/official)"
    prompts = load_prompts_v2()
    summary = {"schema_version": SFT_SCHEMA_VERSION_V2, "compiler_version": COMPILER_VERSION_V2, "variant": "v2",
               "belief_source": BELIEF_SOURCE, "belief_replay_version": REPLAY_VERSION, "query_budget": BENCHMARK_QUERY_BUDGET,
               "prompts": {k: v for k, v in prompts.items() if k not in ("instruction", "last_turn")},
               "compiled_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
               "limit": args.limit, "teachers": {}}
    for teacher in args.teachers.split(","):
        tdir = os.path.join(args.out_dir, teacher)
        stats = {"teacher": teacher, "variant": "v2", "splits": {}}
        for split in splits:
            src = trace_path(args.traces_dir, split, teacher)
            if args.limit is not None:
                import tempfile
                tmp = os.path.join(tempfile.mkdtemp(prefix="v2limit_"), f"{teacher}_{split}.jsonl")
                with open(src) as fi, open(tmp, "w") as fo:
                    for i, line in enumerate(fi):
                        if i >= args.limit:
                            break
                        fo.write(line)
                src = tmp
            info = compile_file(src, os.path.join(tdir, f"{split}.jsonl"), teacher, prompts, args.workers)
            info["query_targets"] = info["rows"] * BENCHMARK_QUERY_BUDGET
            info["final_answer_targets"] = info["rows"]
            stats["splits"][split] = info
            print(f"  {teacher:16s} {split:5s} {info['rows']:5d} rows  guess-consistent {info['guess_consistent_rate']:.3f} "
                  f"identified@18 {info['identified_at_18_rate']:.3f} -> {info['out']}", flush=True)
        stats.update({k: v for k, v in summary.items() if k != "teachers"})
        write_json(os.path.join(tdir, "stats.json"), stats)
        summary["teachers"][teacher] = stats["splits"]
    write_json(os.path.join(args.out_dir, "compile_summary.json"), summary)
    print(f"prompt template sha256 (v2): {prompts['template_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
