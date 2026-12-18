"""Job M-C2 -- compile the v2 (belief-scratchpad) SFT datasets from the FROZEN v1 master traces (v2 plan section 5).

    MTP_OFFLINE=1 python compile_sft_dataset_v2.py --traces-dir data/movie_recommendation/master_traces \
        --out-dir data/movie_recommendation/sft/movie_sft_v2 [--variant v2|v2a] [--teachers elbo_eig,...]

Nothing is regenerated: questions, answers and the teacher's recommendation are the v1 ones; the belief is the
teacher's own theta_hat_by_turn (2 decimals); the scores are the written belief . unseen attribute rows (2 decimals).
The 70B teacher has no belief and is refused.  Per-row metadata records whether the recommendation equals the
argmax of the written scores (QC gate >= 0.95).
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
from movie_task import PUBLIC_FIELDS, normalize_title  # noqa: E402
from sft_format_v2 import (BELIEF_SOURCE, COMPILER_VERSION_V2, SFT_SCHEMA_VERSION_V2, VARIANTS, build_messages_v2,  # noqa: E402
                           final_is_consistent, load_prompts_v2)


def compile_record_v2(tr: dict, prompts: dict, variant: str) -> dict:
    assert tr["question_budget"] == BUDGET and len(tr["interactions"]) == BUDGET
    if tr.get("theta_hat_by_turn") is None or any(x is None for x in tr["theta_hat_by_turn"]):
        raise ValueError(f"{tr['teacher']} / {tr['episode_id']}: no teacher belief -> cannot compile v2")
    public = {k: tr[k] for k in PUBLIC_FIELDS}
    final_idx = tr["teacher_recommendation_idx"]
    msgs = build_messages_v2(prompts, public, tr["interactions"], tr["theta_hat_by_turn"], final_idx, variant)
    unseen = [normalize_title(t) for t in public["unseen_movies_names"]]
    return {"schema_version": SFT_SCHEMA_VERSION_V2, "compiler_version": COMPILER_VERSION_V2, "variant": variant,
            "episode_id": tr["episode_id"], "row_idx": tr["row_idx"], "split": tr["split"], "teacher": tr["teacher"],
            "replicate_id": tr["replicate_id"], "bank_name": tr["bank_name"], "bank_manifest_hash": tr["bank_manifest_hash"],
            "prompt_template_sha256": prompts["template_sha256"], "question_budget": BUDGET,
            "user_model": tr["user_model"], "final_target_source": "teacher_recommendation_at_10",
            "belief_source": BELIEF_SOURCE, "scores_consistent": final_is_consistent(msgs[-1]["content"], unseen),
            "messages": msgs}


def compile_file(trace_file: str, out_file: str, prompts: dict, variant: str) -> Dict:
    n_cons = 0
    n = 0

    def gen():
        nonlocal n_cons, n
        for tr in iter_jsonl(trace_file):
            r = compile_record_v2(tr, prompts, variant)
            n += 1
            n_cons += bool(r["scores_consistent"])
            yield r
    rows = write_jsonl_atomic(out_file, gen())
    return {"source_trace": os.path.abspath(trace_file), "source_trace_sha256": sha256_file(trace_file),
            "out": os.path.abspath(out_file), "out_sha256": sha256_file(out_file), "rows": rows,
            "scores_consistent_rate": n_cons / max(rows, 1)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traces-dir", required=True, dest="traces_dir")
    ap.add_argument("--out-dir", required=True, dest="out_dir")
    ap.add_argument("--variant", default="v2", choices=list(VARIANTS))
    ap.add_argument("--teachers", default=",".join(TEACHERS))
    ap.add_argument("--splits", default=",".join(SFT_SPLITS))
    args = ap.parse_args(argv)
    splits = args.splits.split(",")
    assert all(s in SFT_SPLITS for s in splits), "SFT is compiled from train/val only (never synthetic_test/official)"
    if args.variant == "v2a":
        assert "v2a" in os.path.basename(os.path.normpath(args.out_dir))
    prompts = load_prompts_v2()
    summary = {"schema_version": SFT_SCHEMA_VERSION_V2, "compiler_version": COMPILER_VERSION_V2, "variant": args.variant,
               "belief_source": BELIEF_SOURCE, "question_budget": BUDGET,
               "prompts": {k: v for k, v in prompts.items() if k not in ("instruction", "last_turn")},
               "compiled_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "teachers": {}}
    for teacher in args.teachers.split(","):
        tdir = os.path.join(args.out_dir, teacher)
        stats = {"teacher": teacher, "variant": args.variant, "splits": {}}
        for split in splits:
            info = compile_file(trace_path(args.traces_dir, split, teacher), os.path.join(tdir, f"{split}.jsonl"), prompts, args.variant)
            info["question_targets"] = info["rows"] * BUDGET
            info["final_answer_targets"] = info["rows"]
            stats["splits"][split] = info
            print(f"  {teacher:20s} {split:5s} {info['rows']:5d} rows  scores-consistent {info['scores_consistent_rate']:.3f} -> {info['out']}")
        stats.update({k: v for k, v in summary.items() if k != "teachers"})
        write_json(os.path.join(tdir, "stats.json"), stats)
        summary["teachers"][teacher] = stats["splits"]
    write_json(os.path.join(args.out_dir, "compile_summary.json"), summary)
    print(f"prompt template sha256 (v2): {prompts['template_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
