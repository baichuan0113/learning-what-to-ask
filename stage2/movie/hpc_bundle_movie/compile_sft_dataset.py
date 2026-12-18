"""Job C -- compile Action-only SFT datasets from Master Traces (plan section 15.1).

    MTP_OFFLINE=1 python compile_sft_dataset.py --traces-dir data/movie_recommendation/master_traces \
        --out-dir data/movie_recommendation/sft/movie_sft_v1

Master Trace is the source of truth; no teacher behaviour is regenerated.  Only the 10 questions with
their answers and the teacher's own recommendation (D12) are used; messages are built from the whitelist
(sft_format.build_messages) -- never by serialising a trace and deleting fields.
``--final-target ground_truth`` is a separately named ablation (out dir must contain 'gtfinal').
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

from master_trace_schema import (BUDGET, SFT_SPLITS, TEACHERS, iter_jsonl, sha256_file, trace_path,  # noqa: E402
                                 write_json, write_jsonl_atomic)
from movie_task import PUBLIC_FIELDS  # noqa: E402
from sft_format import COMPILER_VERSION, SFT_SCHEMA_VERSION, build_messages, load_prompts  # noqa: E402


def compile_record(tr: dict, prompts: dict, final_target: str = "teacher") -> dict:
    assert tr["question_budget"] == BUDGET and len(tr["interactions"]) == BUDGET
    if final_target == "teacher":
        final_idx = tr["teacher_recommendation_idx"]
    elif final_target == "ground_truth":
        final_idx = tr["best_unseen_idx"][0]
    else:
        raise ValueError(final_target)
    public = {k: tr[k] for k in PUBLIC_FIELDS}
    msgs = build_messages(prompts, public, tr["interactions"], final_idx)
    return {"schema_version": SFT_SCHEMA_VERSION, "compiler_version": COMPILER_VERSION,
            "episode_id": tr["episode_id"], "row_idx": tr["row_idx"], "split": tr["split"], "teacher": tr["teacher"],
            "replicate_id": tr["replicate_id"], "bank_name": tr["bank_name"], "bank_manifest_hash": tr["bank_manifest_hash"],
            "prompt_template_sha256": prompts["template_sha256"], "question_budget": BUDGET,
            "user_model": tr["user_model"],
            "final_target_source": "teacher_recommendation_at_10" if final_target == "teacher" else "ground_truth_ablation",
            "messages": msgs}


def compile_file(trace_file: str, out_file: str, prompts: dict, final_target: str) -> Dict:
    n = write_jsonl_atomic(out_file, (compile_record(tr, prompts, final_target) for tr in iter_jsonl(trace_file)))
    return {"source_trace": os.path.abspath(trace_file), "source_trace_sha256": sha256_file(trace_file),
            "out": os.path.abspath(out_file), "out_sha256": sha256_file(out_file), "rows": n}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traces-dir", required=True, dest="traces_dir")
    ap.add_argument("--out-dir", required=True, dest="out_dir")
    ap.add_argument("--teachers", default=",".join(TEACHERS))
    ap.add_argument("--splits", default=",".join(SFT_SPLITS))
    ap.add_argument("--final-target", default="teacher", choices=["teacher", "ground_truth"], dest="final_target")
    args = ap.parse_args(argv)
    splits = args.splits.split(",")
    assert all(s in SFT_SPLITS for s in splits), "SFT is compiled from train/val only (never synthetic_test/official)"
    if args.final_target == "ground_truth":
        assert "gtfinal" in os.path.basename(os.path.normpath(args.out_dir))
    prompts = load_prompts()
    summary = {"schema_version": SFT_SCHEMA_VERSION, "compiler_version": COMPILER_VERSION, "final_target": args.final_target,
               "question_budget": BUDGET, "prompts": {k: v for k, v in prompts.items() if k not in ("instruction", "last_turn")},
               "compiled_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "teachers": {}}
    for teacher in args.teachers.split(","):
        tdir = os.path.join(args.out_dir, teacher)
        stats = {"teacher": teacher, "splits": {}}
        for split in splits:
            info = compile_file(trace_path(args.traces_dir, split, teacher), os.path.join(tdir, f"{split}.jsonl"), prompts, args.final_target)
            info["question_targets"] = info["rows"] * BUDGET
            info["final_answer_targets"] = info["rows"]
            stats["splits"][split] = info
            print(f"  {teacher:20s} {split:5s} {info['rows']:5d} rows -> {info['out']}")
        stats.update({k: v for k, v in summary.items() if k != "teachers"})
        write_json(os.path.join(tdir, "stats.json"), stats)
        summary["teachers"][teacher] = stats["splits"]
    write_json(os.path.join(args.out_dir, "compile_summary.json"), summary)
    print(f"prompt template sha256: {prompts['template_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
