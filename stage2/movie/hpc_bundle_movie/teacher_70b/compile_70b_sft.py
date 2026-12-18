"""Compile the Action-only 70B-teacher SFT dataset (plan sections 15.1, 16.4).

    python teacher_70b/compile_70b_sft.py --config teacher_70b/configs/llama31_70b_instruct_teacher.yaml

Master Trace is the source of truth.  Only the 10 (i, j, answer) questions and the
teacher's own recommendation (D12) are used; every chat transcript is built by the
frozen compiler's ``compile_sft_dataset.compile_record`` (whitelist serialiser
``sft_format.build_messages``: same system instruction, configuration message,
question syntax, environment answers, last-turn prompt) -- the 70B dataset differs
from the Bayesian ones only in the teacher-induced questions / answers /
recommendation.  No chain-of-thought, no diagnostics, no hidden fields.
Output: <sft_dir>/llama31_70b_instruct/{train,val}.jsonl + stats.json + report.md and
<sft_dir>/compile_summary.json (same shapes as the frozen compiler writes).
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from common import (SFT_COMPILER_VERSION, frozen_sha256_path, load_config, resolve, sft_file, sft_teacher_dir,  # noqa: E402
                    sha256_file, trace_file, utc_now)
from compile_sft_dataset import compile_record as frozen_compile_record  # noqa: E402
from master_trace_schema import BUDGET, iter_jsonl, write_json, write_jsonl_atomic  # noqa: E402
from movie_task import N_SEEN, N_UNSEEN  # noqa: E402
from sft_format import COMPILER_VERSION, SFT_SCHEMA_VERSION, load_prompts  # noqa: E402


def compile_record(tr: dict, prompts: dict) -> dict:
    """Frozen compile_record on a 70B trace, after asserting the trajectory is complete and legal."""
    ep = tr["episode_id"]
    inter = tr["interactions"]
    assert tr["question_budget"] == BUDGET and len(inter) == BUDGET, f"{ep}: needs exactly {BUDGET} questions (got {len(inter)})"
    pairs = set()
    for a, b, ans in inter:
        assert a is not None and b is not None and 0 <= a < N_SEEN and 0 <= b < N_SEEN and a != b, f"{ep}: invalid question in trace"
        assert (min(a, b), max(a, b)) not in pairs, f"{ep}: repeated question in trace"
        pairs.add((min(a, b), max(a, b)))
        assert ans in ("Yes", "No", "No Preference"), f"{ep}: bad answer {ans!r}"
    k = tr["teacher_recommendation_idx"]
    assert tr.get("final_parse_success", True) and k is not None and 0 <= k < N_UNSEEN, f"{ep}: malformed final recommendation"
    rec = frozen_compile_record(tr, prompts, final_target="teacher")
    rec["compiler_version_70b"] = SFT_COMPILER_VERSION          # frozen compiler_version is kept (validator checks it)
    rec["teacher_model"] = tr["teacher_model"]
    rec["teacher_revision"] = tr["teacher_revision"]
    return rec


def compile_file(trace_path: str, out_path: str, prompts: dict) -> Dict:
    n = write_jsonl_atomic(out_path, (compile_record(tr, prompts) for tr in iter_jsonl(trace_path)))
    return {"source_trace": os.path.abspath(trace_path), "source_trace_sha256": sha256_file(trace_path),
            "out": os.path.abspath(out_path), "out_sha256": sha256_file(out_path), "rows": n,
            "question_targets": n * BUDGET, "final_answer_targets": n}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--force", action="store_true", help="overwrite an existing (unfrozen) SFT dir")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    prompts = load_prompts()
    assert prompts["template_sha256"] == cfg["expected_prompt_template_sha256"], "prompt template hash changed"
    tdir = sft_teacher_dir(cfg)
    if os.path.exists(frozen_sha256_path(cfg)) and not args.force:
        print(f"refusing to recompile: {frozen_sha256_path(cfg)} exists (dataset is frozen)")
        return 3
    if os.path.exists(os.path.join(tdir, "train.jsonl")) and not args.force:
        print(f"refusing to overwrite {tdir} (pass --force before freezing only)")
        return 3
    os.makedirs(tdir, exist_ok=True)
    splits = list(cfg["sft_splits"])
    assert "synthetic_test" not in splits, "SFT is compiled from train/val only"
    stats = {"teacher": cfg["teacher_name"], "teacher_model": cfg["teacher_model"], "teacher_revision": cfg["teacher_revision"],
             "splits": {}, "schema_version": SFT_SCHEMA_VERSION, "compiler_version": COMPILER_VERSION,
             "compiler_version_70b": SFT_COMPILER_VERSION, "final_target": "teacher", "question_budget": BUDGET,
             "prompts": {k: v for k, v in prompts.items() if k not in ("instruction", "last_turn")}, "compiled_utc": utc_now()}
    for split in splits:
        info = compile_file(trace_file(cfg, split), sft_file(cfg, split), prompts)
        stats["splits"][split] = info
        print(f"  {cfg['teacher_name']:22s} {split:5s} {info['rows']:5d} rows -> {info['out']}")
    write_json(os.path.join(tdir, "stats.json"), stats)
    summary = {"schema_version": SFT_SCHEMA_VERSION, "compiler_version": COMPILER_VERSION, "compiler_version_70b": SFT_COMPILER_VERSION,
               "final_target": "teacher", "question_budget": BUDGET, "prompts": stats["prompts"], "compiled_utc": stats["compiled_utc"],
               "teachers": {cfg["teacher_name"]: stats["splits"]}}
    write_json(os.path.join(resolve(cfg["sft_dir"]), "compile_summary.json"), summary)
    L = [f"# 70B-teacher Action-only SFT — {cfg['teacher_model']} (Movie Recommendation)", "", f"Compiled {stats['compiled_utc']}.", "",
         "```text", f"schema            = {SFT_SCHEMA_VERSION} (same chat schema as the Bayesian-teacher SFT)",
         f"compiler          = {COMPILER_VERSION} (frozen compile_sft_dataset.compile_record) via {SFT_COMPILER_VERSION}",
         f"prompt template   = {prompts['template_sha256']}",
         f"question budget   = {BUDGET} questions + 1 recommendation", "targets           = 70B <question>...</question> x 10 + 70B <recommend>TITLE</recommend>",
         "excluded          = theta_star, utilities, ranks, diagnostics, latency, raw outputs, chain-of-thought", "```", "",
         "| split | rows | question targets | final targets | sha256 |", "|---|---:|---:|---:|---|"]
    for s, i in stats["splits"].items():
        L.append(f"| {s} | {i['rows']} | {i['question_targets']} | {i['final_answer_targets']} | {i['out_sha256'][:16]}… |")
    with open(os.path.join(tdir, "report.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"prompt template sha256: {prompts['template_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
