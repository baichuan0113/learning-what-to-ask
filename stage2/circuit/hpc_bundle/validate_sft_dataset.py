"""SFT dataset QC (plan sections 32-33) -- hard checks, non-zero exit on failure.

    MTP_OFFLINE=1 python validate_sft_dataset.py \
        --sft-dir data/circuit_decoding/sft/circuit_sft_v1 \
        --traces-dir data/circuit_decoding/master_traces \
        --bank data/circuit_decoding/episode_bank_main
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

from master_trace_schema import (BENCHMARK_QUERY_BUDGET, SFT_SPLITS, TEACHERS,  # noqa: E402
                                 bank_info, load_raw_bank_split, read_jsonl, sha256_file,
                                 trace_path, write_json)
from sft_format import (COMPILER_VERSION, SFT_SCHEMA_VERSION, load_prompts,  # noqa: E402
                        parse_answer, parse_guess, parse_query, visible_text)
from validate_master_traces import QC  # noqa: E402

BITRUN_RE = re.compile(r"[01]{8,}")


def _structure(msgs: List[dict], b: int):
    """Parse the canonical structure; returns (actions, answers, guess) or raises."""
    if len(msgs) != 2 + 2 * b + 2:
        raise ValueError(f"expected {2 + 2 * b + 2} messages, got {len(msgs)}")
    if msgs[0]["role"] != "system" or msgs[1]["role"] != "user":
        raise ValueError("first two messages must be system, user")
    actions, answers = [], []
    for k in range(b):
        q, a = msgs[2 + 2 * k], msgs[3 + 2 * k]
        if q["role"] != "assistant" or a["role"] != "user":
            raise ValueError(f"turn {k}: roles must be assistant, user")
        actions.append(parse_query(q["content"]))
        answers.append(parse_answer(a["content"]))
    if msgs[-2]["role"] != "user" or msgs[-1]["role"] != "assistant":
        raise ValueError("last two messages must be user (last-turn prompt), assistant (guess)")
    return actions, answers, parse_guess(msgs[-1]["content"])


def validate_file(rows: List[dict], traces: List[dict], raw_bank: List[dict], split: str,
                  teacher: str, prompts: dict, qc: QC, expect_final: str = "teacher"):
    b = BENCHMARK_QUERY_BUDGET
    tag = f"{split}/{teacher}"
    qc.check(f"{tag}: row count == traces == bank split", len(rows) == len(traces) == len(raw_bank),
             {"sft": len(rows), "traces": len(traces), "bank": len(raw_bank)})
    bad: Counter = Counter()
    ex: Dict[str, str] = {}
    example_guess = parse_guess(re.search(r"<guess>[01]{24}</guess>", prompts["last_turn"]).group(0))

    def flag(kind, ep):
        bad[kind] += 1
        ex.setdefault(kind, ep)

    for i, r in enumerate(rows):
        ep = r.get("episode_id", f"#{i}")
        tr = traces[i] if i < len(traces) else None
        raw = raw_bank[i] if i < len(raw_bank) else None
        if r.get("schema_version") != SFT_SCHEMA_VERSION or r.get("compiler_version") != COMPILER_VERSION:
            flag("schema/compiler version", ep)
        if r.get("prompt_template_sha256") != prompts["template_sha256"]:
            flag("prompt template hash", ep)
        if r.get("query_budget") != b or r.get("teacher") != teacher or r.get("split") != split:
            flag("metadata (budget/teacher/split)", ep)
        msgs = r.get("messages")
        if not isinstance(msgs, list) or not all(isinstance(m, dict) and set(m) == {"role", "content"} for m in msgs):
            flag("messages structure", ep)
            continue
        if any(m["role"] not in ("system", "user", "assistant") for m in msgs):
            flag("invalid role", ep)
        # 32.1 format
        try:
            actions, answers, guess = _structure(msgs, b)
        except ValueError as e:
            flag(f"chat structure: {str(e)[:40]}", ep)
            continue
        if msgs[0]["content"] != prompts["instruction"] or msgs[-2]["content"] != prompts["last_turn"]:
            flag("prompt text differs from frozen template", ep)
        # 32.2 repeats
        if len(set(actions)) != b:
            flag("repeated query", ep)
        if tr is None or raw is None or tr["episode_id"] != ep or raw["episode_id"] != ep:
            flag("episode_id != trace/bank row", ep)
            continue
        theta = raw["theta_star"]
        # 32.5 fidelity
        if actions != [a for a, _ in tr["interactions"][:b]]:
            flag("query sequence != trace interactions[:18]", ep)
        if answers != [y for _, y in tr["interactions"][:b]]:
            flag("answers != trace answers", ep)
        if any(y != int(theta[a]) for a, y in zip(actions, answers)):
            flag("answer != theta_star[action]", ep)
        if expect_final == "teacher" and guess != tr["teacher_final_guess_at_18"]:
            flag("final guess != teacher MAP@18", ep)
        if expect_final == "teacher" and guess != tr["map_table_by_turn"][b]:
            flag("final guess != map_table_by_turn[18]", ep)
        # 32.3 causality + turns 19-24 never visible
        later = tr["interactions"][b:]
        vis_all = visible_text(msgs)
        for k in range(b):
            prefix = "\n".join(m["content"] for m in msgs[: 2 + 2 * k])       # context before query k
            # the fixed instruction contains one example query (B(0,1,1)); any other occurrence of a
            # not-yet-asked query name in the prefix would be future information
            if any(prefix.count(parse_query_name(a)) > prompts["instruction"].count(parse_query_name(a))
                   for a in actions[k:]):
                flag("future query visible before it is asked", ep)
                break
        for a, _ in later:
            name = parse_query_name(a)
            if vis_all.count(name) > prompts["instruction"].count(name) + sum(1 for x in actions if x == a):
                flag("turn 19-24 query visible", ep)
                break
        # 32.4 hidden-state leakage on model-visible text
        if theta in vis_all or tr["ground_truth_final"] in vis_all:
            flag("theta_star visible", ep)
        for c in raw["circuits_hidden"]:
            if c in vis_all:
                flag("circuits_hidden visible", ep)
        for t8 in raw.get("truth_tables_hidden", {}).values():
            for run in BITRUN_RE.findall(vis_all):
                if run != example_guess and t8 in run:
                    flag("truth_tables_hidden visible", ep)
        if json.dumps(raw.get("gate_allocation_hidden")) in vis_all:
            flag("gate_allocation_hidden visible", ep)
        for run in BITRUN_RE.findall(vis_all):
            if run != example_guess:
                flag("unexpected long bit-string in visible text", ep)
                break
        for kw in ("posterior", "entropy", "EIG", "version space", "map_table", "success"):
            if kw in vis_all and kw not in prompts["instruction"] and kw not in prompts["last_turn"]:
                flag(f"diagnostic keyword '{kw}' visible", ep)
        # final assistant message must be exactly the guess
        if msgs[-1]["content"] != f"<guess>{guess}</guess>":
            flag("final message not a bare guess", ep)
    for kind, n in bad.items():
        qc.check(f"{tag}: {kind}", False, {"count": n, "example": ex[kind]})
    if not bad:
        qc.check(f"{tag}: per-row checks (format/repeats/causality/leakage/fidelity)", True, {"rows": len(rows)})


def parse_query_name(a: int) -> str:
    from sft_format import action_to_query_text
    return action_to_query_text(a)[len("<query>"):-len("</query>")]


def cross_teacher_checks(sft_dir: str, teachers: List[str], splits: List[str], bank: dict, qc: QC,
                         per: Dict[str, Dict[str, List[dict]]]):
    """Section 33: everything except teacher behaviour must be identical."""
    for split in splits:
        ids = {t: [r["episode_id"] for r in per[t][split]] for t in teachers}
        qc.check(f"cross-teacher {split}: same episode IDs (same order)",
                 all(ids[t] == ids[teachers[0]] for t in teachers))
        theta = {t: sorted(r["_theta"] for r in per[t][split]) for t in teachers}
        qc.check(f"cross-teacher {split}: same theta_star multiset",
                 all(theta[t] == theta[teachers[0]] for t in teachers))
        inv = {t: Counter(r["_inv"] for r in per[t][split]) for t in teachers}
        qc.check(f"cross-teacher {split}: same inventory distribution",
                 all(inv[t] == inv[teachers[0]] for t in teachers), dict(inv[teachers[0]]))
        hashes = {t: {r["bank_manifest_hash"] for r in per[t][split]} for t in teachers}
        qc.check(f"cross-teacher {split}: same active bank hash",
                 all(h == {bank["bank_manifest_hash"]} for h in hashes.values()))
        reps = {t: Counter(r["replicate_id"] for r in per[t][split]) for t in teachers}
        qc.check(f"cross-teacher {split}: same replicate count",
                 all(reps[t] == reps[teachers[0]] for t in teachers) and set(reps[teachers[0]]) == {0})
        ph = {t: {r["prompt_template_sha256"] for r in per[t][split]} for t in teachers}
        qc.check(f"cross-teacher {split}: same prompt template hash",
                 all(len(v) == 1 and v == ph[teachers[0]] for v in ph.values()))
        ver = {t: {(r["schema_version"], r["compiler_version"], r["query_budget"]) for r in per[t][split]} for t in teachers}
        qc.check(f"cross-teacher {split}: same schema/compiler version and 18-query budget",
                 all(v == {(SFT_SCHEMA_VERSION, COMPILER_VERSION, BENCHMARK_QUERY_BUDGET)} for v in ver.values()))
        sysmsg = {t: {r["messages"][0]["content"] for r in per[t][split]} for t in teachers}
        qc.check(f"cross-teacher {split}: identical system prompt text",
                 all(len(v) == 1 and v == sysmsg[teachers[0]] for v in sysmsg.values()))


def validate_all(sft_dir: str, traces_dir: str, bank_dir: str, teachers: List[str], splits: List[str],
                 expect_final: str = "teacher") -> dict:
    qc = QC()
    bank = bank_info(bank_dir)
    prompts = load_prompts()
    per: Dict[str, Dict[str, List[dict]]] = {}
    files = {}
    for teacher in teachers:
        per[teacher] = {}
        for split in splits:
            p = os.path.join(sft_dir, teacher, f"{split}.jsonl")
            if not os.path.exists(p):
                qc.check(f"{split}/{teacher}: SFT file exists", False, p)
                per[teacher][split] = []
                continue
            rows = read_jsonl(p)
            traces = read_jsonl(trace_path(traces_dir, split, teacher))
            raw = load_raw_bank_split(bank_dir, split)
            files[f"{split}/{teacher}"] = {"path": os.path.abspath(p), "sha256": sha256_file(p), "rows": len(rows)}
            validate_file(rows, traces, raw, split, teacher, prompts, qc, expect_final)
            # 32.6 split fidelity
            bank_ids = [r["episode_id"] for r in raw]
            bank_theta = sorted(r["theta_star"] for r in raw)
            by_id = {r["episode_id"]: r for r in raw}
            for r in rows:
                r["_theta"] = by_id.get(r["episode_id"], {}).get("theta_star")
                r["_inv"] = json.dumps(by_id.get(r["episode_id"], {}).get("components"), sort_keys=True)
            qc.check(f"{split}/{teacher}: episode IDs == bank split", [r["episode_id"] for r in rows] == bank_ids)
            qc.check(f"{split}/{teacher}: theta_star multiset == bank split",
                     sorted(r["_theta"] for r in rows) == bank_theta)
            per[teacher][split] = rows
    tv = {s: {r["_theta"] for t in teachers for r in per[t].get(s, [])} for s in splits}
    if "train" in tv and "val" in tv:
        qc.check("split integrity: no theta_star crosses train <-> val (SFT)", not (tv["train"] & tv["val"]))
    if all(per[t].get(s) for t in teachers for s in splits):
        cross_teacher_checks(sft_dir, teachers, splits, bank, qc, per)
    return {"status": "PASS" if qc.ok else "FAIL", "n_checks": len(qc.checks), "n_failed": len(qc.failures),
            "failures": qc.failures, "bank": bank,
            "prompts": {k: v for k, v in prompts.items() if k not in ("instruction", "last_turn")},
            "files": files, "checks": qc.checks}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-dir", required=True, dest="sft_dir")
    ap.add_argument("--traces-dir", required=True, dest="traces_dir")
    ap.add_argument("--bank", default=os.path.join(HERE, "data", "circuit_decoding", "episode_bank_main"))
    ap.add_argument("--teachers", default=",".join(TEACHERS))
    ap.add_argument("--splits", default=",".join(SFT_SPLITS))
    ap.add_argument("--expect-final", default="teacher", choices=["teacher", "ground_truth"], dest="expect_final")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    res = validate_all(args.sft_dir, args.traces_dir, args.bank, args.teachers.split(","), args.splits.split(","),
                       args.expect_final)
    out = args.out or os.path.join(args.sft_dir, "sft_qc.json")
    write_json(out, res)
    print(f"SFT QC: {res['status']} ({res['n_checks']} checks, {res['n_failed']} failed) -> {out}")
    for f in res["failures"]:
        print("  FAIL", f)
    return 0 if res["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
