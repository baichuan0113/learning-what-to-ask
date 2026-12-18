"""Compile the Action-only 70B-teacher SFT dataset (plan sections 11, 19, 20).

    python teacher_70b/compile_70b_sft.py --config teacher_70b/configs/llama31_70b_instruct_teacher.yaml

Master Trace is the source of truth.  Only the 18 (action, answer) pairs and
the teacher's final 24-bit guess are used; the chat transcript is built by the
SAME ``sft_format.build_messages`` whitelist serialiser as the ELBO+EIG SFT
(same system instruction, public config, query syntax, environment answers,
last-turn prompt) -- the two datasets differ only in the teacher-induced
queries / answers / final guess.  No chain-of-thought, no diagnostics, no
hidden fields.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from common import (SFT_COMPILER_VERSION, load_config, resolve, sft_file, sha256_file, trace_file,  # noqa: E402
                    utc_now)
from master_trace_schema import iter_jsonl, write_json, write_jsonl_atomic  # noqa: E402
from sft_format import SFT_SCHEMA_VERSION, build_messages, load_prompts, parse_guess  # noqa: E402


def compile_record(tr: dict, prompts: dict, budget: int) -> dict:
    assert tr["query_budget"] == budget
    interactions = tr["interactions"]
    assert len(interactions) == budget and len({a for a, _ in interactions}) == budget, \
        f"{tr['episode_id']}: needs exactly {budget} distinct valid queries (got {len(interactions)})"
    guess = tr["teacher_final_guess_at_18"]
    assert tr["final_parse_success"] and guess == parse_guess(tr["raw_final_output"]), f"{tr['episode_id']}: malformed final guess"
    msgs = build_messages(prompts, tr["components"], interactions, guess, num_circuits=3, num_inputs=3)
    return {
        "schema_version": SFT_SCHEMA_VERSION,            # same chat schema as circuit_sft_v1 (training loader)
        "compiler_version": SFT_COMPILER_VERSION,
        "episode_id": tr["episode_id"], "row_idx": tr["row_idx"], "split": tr["split"],
        "teacher": tr["teacher"], "teacher_model": tr["teacher_model"], "teacher_revision": tr["teacher_revision"],
        "replicate_id": 0, "bank_name": tr["bank_name"], "bank_manifest_hash": tr["bank_manifest_hash"],
        "prompt_template_sha256": prompts["template_sha256"], "query_budget": budget,
        "final_target_source": "teacher_70b_final_guess_at_18",
        "messages": msgs,
    }


def compile_file(trace_path: str, out_path: str, prompts: dict, budget: int) -> Dict:
    n = write_jsonl_atomic(out_path, (compile_record(tr, prompts, budget) for tr in iter_jsonl(trace_path)))
    return {"source_trace": os.path.abspath(trace_path), "source_trace_sha256": sha256_file(trace_path),
            "out": os.path.abspath(out_path), "out_sha256": sha256_file(out_path), "rows": n,
            "query_targets": n * budget, "final_answer_targets": n}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--force", action="store_true", help="overwrite an existing (unfrozen) SFT dir")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    prompts = load_prompts()
    assert prompts["template_sha256"] == cfg["expected_prompt_template_sha256"], "prompt template hash changed"
    tdir = os.path.join(resolve(cfg["sft_dir"]), cfg["teacher_name"])
    frozen_txt = os.path.join(resolve(cfg["frozen_dir"]), f"{cfg['frozen_version']}_sha256.txt")
    if os.path.exists(frozen_txt) and not args.force:
        print(f"refusing to recompile: {frozen_txt} exists (dataset is frozen)")
        return 3
    if os.path.exists(os.path.join(tdir, "train.jsonl")) and not args.force:
        print(f"refusing to overwrite {tdir} (pass --force before freezing only)")
        return 3
    os.makedirs(tdir, exist_ok=True)
    b = int(cfg["query_budget"])
    stats = {"teacher": cfg["teacher_name"], "teacher_model": cfg["teacher_model"], "teacher_revision": cfg["teacher_revision"],
             "schema_version": SFT_SCHEMA_VERSION, "compiler_version": SFT_COMPILER_VERSION,
             "final_target": "teacher_70b_final_guess_at_18", "query_budget": b,
             "prompts": {k: v for k, v in prompts.items() if k not in ("instruction", "last_turn")},
             "compiled_utc": utc_now(), "splits": {}}
    for split in cfg["splits"]:
        info = compile_file(trace_file(cfg, split), sft_file(cfg, split), prompts, b)
        stats["splits"][split] = info
        print(f"  {cfg['teacher_name']:22s} {split:5s} {info['rows']:5d} rows -> {info['out']}")
    write_json(os.path.join(tdir, "stats.json"), stats)
    L = [f"# 70B-teacher Action-only SFT — {cfg['teacher_model']}", "", f"Compiled {stats['compiled_utc']}.", "",
         "```text", f"schema            = {SFT_SCHEMA_VERSION} (same chat schema as the ELBO+EIG SFT)",
         f"compiler          = {SFT_COMPILER_VERSION}", f"prompt template   = {prompts['template_sha256']}",
         f"query budget      = {b} queries + 1 final guess", "targets           = 70B <query>...</query> x 18 + 70B <guess>24 bits</guess>",
         "excluded          = theta_star, circuits_hidden, EIG diagnostics, latency, turns > 18, chain-of-thought", "```", "",
         "| split | rows | query targets | final targets | sha256 |", "|---|---:|---:|---:|---|"]
    for s, i in stats["splits"].items():
        L.append(f"| {s} | {i['rows']} | {i['query_targets']} | {i['final_answer_targets']} | {i['out_sha256'][:16]}… |")
    with open(os.path.join(tdir, "report.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"prompt template sha256: {prompts['template_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
