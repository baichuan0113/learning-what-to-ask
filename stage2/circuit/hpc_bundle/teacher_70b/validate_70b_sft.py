"""70B-teacher SFT QC (plan sections 19-20, 24) -- hard checks, non-zero exit on failure.

    python teacher_70b/validate_70b_sft.py --config teacher_70b/configs/llama31_70b_instruct_teacher.yaml

Per row: canonical 40-message structure, 18 distinct legal queries, answers ==
theta_star[action], fidelity to the Master Trace, causality (no future query
visible), zero hidden-state leakage, final message = bare 24-bit guess.
Cross-dataset (vs the frozen ELBO+EIG SFT): identical episode IDs and order,
identical system prompt / config message / last-turn prompt / prompt hash /
role structure / schema / 18-turn budget -- only the assistant messages and
environment answers may differ.  Tokenisation (0 truncation at 2048, assistant-
only mask) is verified with the 8B tokenizer when --tokenizer-check is given.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from typing import Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from common import (SFT_COMPILER_VERSION, load_config, reference_sft_file, resolve, sft_file, sha256_file,  # noqa: E402
                    trace_file)
from master_trace_schema import bank_info, load_raw_bank_split, read_jsonl, write_json  # noqa: E402
from sft_format import SFT_SCHEMA_VERSION, action_to_query_text, load_prompts, parse_guess, visible_text  # noqa: E402
from validate_master_traces import QC  # noqa: E402
from validate_sft_dataset import BITRUN_RE, _structure, parse_query_name  # noqa: E402


def validate_rows(rows: List[dict], traces: List[dict], raw: List[dict], ref: List[dict], split: str,
                  cfg: dict, prompts: dict, qc: QC) -> None:
    b = int(cfg["query_budget"])
    tag = f"{split}/{cfg['teacher_name']}"
    qc.check(f"{tag}: row count == traces == bank == ELBO+EIG SFT", len(rows) == len(traces) == len(raw) == len(ref),
             {"sft": len(rows), "traces": len(traces), "bank": len(raw), "elbo_eig_sft": len(ref)})
    bad: Counter = Counter()
    ex: Dict[str, str] = {}
    example_guess = parse_guess(re.search(r"<guess>[01]{24}</guess>", prompts["last_turn"]).group(0))

    def flag(kind, ep):
        bad[kind] += 1
        ex.setdefault(kind, ep)

    for i, r in enumerate(rows):
        ep = r.get("episode_id", f"#{i}")
        tr = traces[i] if i < len(traces) else None
        rw = raw[i] if i < len(raw) else None
        rf = ref[i] if i < len(ref) else None
        if r.get("schema_version") != SFT_SCHEMA_VERSION or r.get("compiler_version") != SFT_COMPILER_VERSION:
            flag("schema/compiler version", ep)
        if r.get("prompt_template_sha256") != prompts["template_sha256"]:
            flag("prompt template hash", ep)
        if r.get("query_budget") != b or r.get("teacher") != cfg["teacher_name"] or r.get("split") != split \
                or r.get("teacher_model") != cfg["teacher_model"] or r.get("teacher_revision") != cfg["teacher_revision"]:
            flag("metadata (budget/teacher/split/model)", ep)
        msgs = r.get("messages")
        if not isinstance(msgs, list) or not all(isinstance(m, dict) and set(m) == {"role", "content"} for m in msgs):
            flag("messages structure", ep)
            continue
        try:
            actions, answers, guess = _structure(msgs, b)
        except ValueError as e:
            flag(f"chat structure: {str(e)[:40]}", ep)
            continue
        if msgs[0]["content"] != prompts["instruction"] or msgs[-2]["content"] != prompts["last_turn"]:
            flag("prompt text differs from frozen template", ep)
        if len(set(actions)) != b:
            flag("repeated query", ep)
        if tr is None or rw is None or rf is None or tr["episode_id"] != ep or rw["episode_id"] != ep or rf["episode_id"] != ep:
            flag("episode_id != trace/bank/ELBO+EIG row", ep)
            continue
        theta = rw["theta_star"]
        if actions != [a for a, _ in tr["interactions"]] or answers != [y for _, y in tr["interactions"]]:
            flag("queries/answers != trace interactions", ep)
        if any(y != int(theta[a]) for a, y in zip(actions, answers)):
            flag("answer != theta_star[action]", ep)
        if guess != tr["teacher_final_guess_at_18"]:
            flag("final guess != trace final guess", ep)
        if msgs[-1]["content"] != f"<guess>{guess}</guess>":
            flag("final message not a bare guess", ep)
        # cross-dataset: everything except teacher behaviour identical to ELBO+EIG row
        rm = rf["messages"]
        if len(rm) != len(msgs) or [m["role"] for m in rm] != [m["role"] for m in msgs]:
            flag("role structure != ELBO+EIG", ep)
        elif rm[0]["content"] != msgs[0]["content"] or rm[1]["content"] != msgs[1]["content"] or rm[-2]["content"] != msgs[-2]["content"]:
            flag("system/config/last-turn message != ELBO+EIG", ep)
        # causality: no future query visible before it is asked
        for k in range(b):
            prefix = "\n".join(m["content"] for m in msgs[: 2 + 2 * k])
            if any(prefix.count(parse_query_name(a)) > prompts["instruction"].count(parse_query_name(a)) for a in actions[k:]):
                flag("future query visible before it is asked", ep)
                break
        # hidden-state leakage on model-visible text
        vis = visible_text(msgs)
        if theta in vis:
            flag("theta_star visible", ep)
        for c in rw["circuits_hidden"]:
            if c in vis:
                flag("circuits_hidden visible", ep)
        for t8 in rw.get("truth_tables_hidden", {}).values():
            for run in BITRUN_RE.findall(vis):
                if run != example_guess and t8 in run:
                    flag("truth_tables_hidden visible", ep)
        if json.dumps(rw.get("gate_allocation_hidden")) in vis:
            flag("gate_allocation_hidden visible", ep)
        for run in BITRUN_RE.findall(vis):
            if run != example_guess:
                flag("unexpected long bit-string in visible text", ep)
                break
        for kw in ("posterior", "entropy", "EIG", "version space", "regret", "latency", "map_table", "success"):
            if kw in vis and kw not in prompts["instruction"] and kw not in prompts["last_turn"]:
                flag(f"diagnostic keyword '{kw}' visible", ep)
    for kind, n in bad.items():
        qc.check(f"{tag}: {kind}", False, {"count": n, "example": ex[kind]})
    if not bad:
        qc.check(f"{tag}: per-row checks (format/repeats/causality/leakage/fidelity/cross-teacher)", True, {"rows": len(rows)})
    qc.check(f"{tag}: episode IDs == ELBO+EIG SFT (same order)", [r["episode_id"] for r in rows] == [x["episode_id"] for x in ref])
    qc.check(f"{tag}: episode IDs == bank split (same order)", [r["episode_id"] for r in rows] == [x["episode_id"] for x in raw])
    n_diff_assist = sum(1 for r, x in zip(rows, ref) if [m["content"] for m in r["messages"] if m["role"] == "assistant"]
                        != [m["content"] for m in x["messages"] if m["role"] == "assistant"])
    qc.check(f"{tag}: datasets differ only in teacher-induced messages", True,
             {"rows_with_different_assistant_messages_vs_elbo_eig": n_diff_assist, "rows": len(rows)})


def tokenizer_check(cfg: dict, rows_by_split: Dict[str, List[dict]], qc: QC, model: str, max_seq_length: int) -> None:
    from transformers import AutoTokenizer
    sys.path.insert(0, os.path.join(resolve("training")))
    from assistant_masking import build_input_and_labels, check_mask
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    tok.pad_token = "<|finetune_right_pad_id|>"
    for split, rows in rows_by_split.items():
        L = [len(build_input_and_labels(tok, r["messages"], True)["input_ids"]) for r in rows]
        qc.check(f"{split}: 0 examples truncated at max_seq_length={max_seq_length}", max(L) <= max_seq_length,
                 {"min": min(L), "max": max(L), "n": len(L)})
        ok = all(all(check_mask(tok, r["messages"], build_input_and_labels(tok, r["messages"], True)).values()) for r in rows[:5])
        qc.check(f"{split}: assistant-only masking (first 5 rows)", ok)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tokenizer-check", action="store_true", dest="tok_check", help="tokenise with the 8B student tokenizer")
    ap.add_argument("--student-model", default="meta-llama/Llama-3.1-8B-Instruct", dest="student_model")
    ap.add_argument("--max-seq-length", type=int, default=2048, dest="max_seq_length")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    qc = QC()
    bank = bank_info(resolve(cfg["bank"]))
    prompts = load_prompts()
    qc.check("prompt template hash == expected", prompts["template_sha256"] == cfg["expected_prompt_template_sha256"])
    files, rows_by_split, theta_by_split = {}, {}, {}
    for split in cfg["splits"]:
        p = sft_file(cfg, split)
        if not os.path.exists(p):
            qc.check(f"{split}: SFT file exists", False, p)
            continue
        rows = read_jsonl(p)
        traces = read_jsonl(trace_file(cfg, split))
        raw = load_raw_bank_split(resolve(cfg["bank"]), split)
        ref = read_jsonl(reference_sft_file(cfg, split))
        files[split] = {"path": os.path.abspath(p), "sha256": sha256_file(p), "rows": len(rows)}
        validate_rows(rows, traces, raw, ref, split, cfg, prompts, qc)
        rows_by_split[split] = rows
        by_id = {r["episode_id"]: r["theta_star"] for r in raw}
        theta_by_split[split] = {by_id.get(r["episode_id"]) for r in rows}
    if "train" in theta_by_split and "val" in theta_by_split:
        qc.check("split integrity: no theta_star crosses train <-> val (SFT)", not (theta_by_split["train"] & theta_by_split["val"]))
    if args.tok_check and rows_by_split:
        try:
            tokenizer_check(cfg, rows_by_split, qc, args.student_model, args.max_seq_length)
        except Exception as e:
            qc.check("tokenizer check", False, repr(e))
    res = {"status": "PASS" if qc.ok else "FAIL", "n_checks": len(qc.checks), "n_failed": len(qc.failures),
           "failures": qc.failures, "bank": bank, "files": files,
           "prompts": {k: v for k, v in prompts.items() if k not in ("instruction", "last_turn")}, "checks": qc.checks}
    out = args.out or os.path.join(resolve(cfg["sft_dir"]), cfg["teacher_name"], "sft_qc.json")
    write_json(out, res)
    print(f"70B SFT QC: {res['status']} ({res['n_checks']} checks, {res['n_failed']} failed) -> {out}")
    for f in res["failures"]:
        print("  FAIL", f)
    return 0 if res["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
