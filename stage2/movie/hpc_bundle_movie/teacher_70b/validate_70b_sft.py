"""70B-teacher SFT QC (plan sections 15.2-15.3, 16.4) -- hard checks, non-zero exit on failure.

    python teacher_70b/validate_70b_sft.py --config teacher_70b/configs/llama31_70b_instruct_teacher.yaml [--tokenizer-check]

Runs the FROZEN ``validate_sft_dataset.validate_all`` with the 70B teacher name (format,
fidelity to the 70B Master Trace, D1 answers, causality, hidden-field scan, official
leakage, split integrity) and adds the cross-dataset checks against the frozen
Bayesian-teacher SFT: identical episode IDs and order, identical system / configuration /
last-turn messages, identical role structure, prompt hash, schema, budget -- only the
assistant messages and the environment answers may differ.  ``--tokenizer-check``
tokenises every dialogue with the 8B student tokenizer (chat template) and requires
0 truncation at max_seq_length.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from typing import Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from common import load_config, reference_sft_file, resolve, sft_file, trace_file  # noqa: E402
from master_trace_schema import read_jsonl, write_json  # noqa: E402
from validate_master_traces import QC  # noqa: E402
from validate_sft_dataset import validate_all as frozen_validate_all  # noqa: E402


def cross_reference_checks(cfg: dict, rows_by_split: Dict[str, List[dict]], qc: QC, allow_missing_reference: bool) -> None:
    for split, rows in rows_by_split.items():
        p = reference_sft_file(cfg, split)
        tag = f"{split}/{cfg['teacher_name']} vs {cfg['reference_teacher']} SFT"
        if not os.path.exists(p):
            qc.check(f"{tag}: reference SFT present", allow_missing_reference, p + (" (missing, allowed)" if allow_missing_reference else " (missing)"))
            continue
        ref = read_jsonl(p)
        qc.check(f"{tag}: episode IDs identical (same order)", [r["episode_id"] for r in rows] == [x["episode_id"] for x in ref],
                 {"rows": len(rows), "reference": len(ref)})
        bad: Counter = Counter()
        n_diff = 0
        for r, x in zip(rows, ref):
            m, rm = r["messages"], x["messages"]
            if len(m) != len(rm) or [a["role"] for a in m] != [a["role"] for a in rm]:
                bad["role structure differs"] += 1
                continue
            if m[0]["content"] != rm[0]["content"] or m[1]["content"] != rm[1]["content"] or m[-2]["content"] != rm[-2]["content"]:
                bad["system/config/last-turn message differs"] += 1
            if r["prompt_template_sha256"] != x["prompt_template_sha256"] or r["schema_version"] != x["schema_version"] \
                    or r["question_budget"] != x["question_budget"] or r["user_model"] != x["user_model"] or r["bank_manifest_hash"] != x["bank_manifest_hash"]:
                bad["prompt hash / schema / budget / user model / bank differs"] += 1
            if [a["content"] for a in m if a["role"] == "assistant"] != [a["content"] for a in rm if a["role"] == "assistant"]:
                n_diff += 1
        for k, n in bad.items():
            qc.check(f"{tag}: {k}", False, {"count": n})
        if not bad:
            qc.check(f"{tag}: identical prompt / structure, only teacher-induced messages differ", True,
                     {"rows_with_different_assistant_messages": n_diff, "rows": len(rows)})


def tokenizer_check(rows_by_split: Dict[str, List[dict]], qc: QC, model: str, max_seq_length: int) -> None:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    for split, rows in rows_by_split.items():
        L = [len(tok.apply_chat_template(r["messages"], tokenize=True, add_generation_prompt=False)) for r in rows]
        qc.check(f"{split}: 0 dialogues truncated at max_seq_length={max_seq_length} ({model})", max(L) <= max_seq_length,
                 {"min": min(L), "max": max(L), "mean": sum(L) / len(L), "n": len(L)})


def validate(cfg: dict, allow_missing_reference: bool = False, tok_check: bool = False,
             student_model: str = "meta-llama/Llama-3.1-8B-Instruct", max_seq_length: int = 4096) -> dict:
    res = frozen_validate_all(resolve(cfg["sft_dir"]), resolve(cfg["traces_dir"]), resolve(cfg["bank"]), [cfg["teacher_name"]],
                              list(cfg["sft_splits"]), resolve(cfg["official_manifest"]), "teacher")
    qc = QC()
    qc.checks.update(res["checks"])
    qc.failures.extend(res["failures"])
    qc.check("prompt template hash == expected", res["prompts"]["template_sha256"] == cfg["expected_prompt_template_sha256"])
    rows_by_split = {s: read_jsonl(sft_file(cfg, s)) for s in cfg["sft_splits"] if os.path.exists(sft_file(cfg, s))}
    for s, rows in rows_by_split.items():
        tr = read_jsonl(trace_file(cfg, s))
        qc.check(f"{s}: teacher model/revision carried from the traces", all(r.get("teacher_model") == cfg["teacher_model"]
                 and r.get("teacher_revision") == cfg["teacher_revision"] for r in rows) and len(rows) == len(tr))
    cross_reference_checks(cfg, rows_by_split, qc, allow_missing_reference)
    if tok_check and rows_by_split:
        try:
            tokenizer_check(rows_by_split, qc, student_model, max_seq_length)
        except Exception as e:
            qc.check("tokenizer check", False, repr(e))
    return {"status": "PASS" if qc.ok else "FAIL", "n_checks": len(qc.checks), "n_failed": len(qc.failures), "failures": qc.failures,
            "bank": res["bank"], "files": res["files"], "prompts": res["prompts"], "checks": qc.checks}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--allow-missing-reference", action="store_true", dest="allow_missing_reference")
    ap.add_argument("--tokenizer-check", action="store_true", dest="tok_check", help="tokenise with the 8B student tokenizer")
    ap.add_argument("--student-model", default="meta-llama/Llama-3.1-8B-Instruct", dest="student_model")
    ap.add_argument("--max-seq-length", type=int, default=4096, dest="max_seq_length")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    res = validate(cfg, args.allow_missing_reference, args.tok_check, args.student_model, args.max_seq_length)
    out = args.out or os.path.join(resolve(cfg["sft_dir"]), "sft_qc.json")
    write_json(out, res)
    print(f"70B SFT QC: {res['status']} ({res['n_checks']} checks, {res['n_failed']} failed) -> {out}")
    for f in res["failures"]:
        print("  FAIL", f)
    return 0 if res["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
