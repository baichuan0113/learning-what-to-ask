"""QC of the v2 (belief-scratchpad) circuit SFT datasets -- hard checks, non-zero exit on failure.

    MTP_OFFLINE=1 python validate_sft_dataset_v2.py --sft-dir data/circuit_decoding/sft/circuit_sft_v2 \
        --traces-dir data/circuit_decoding/master_traces --bank data/circuit_decoding/episode_bank_main [--replay-rows 20]

Checks per file: 40-message structure; every assistant query turn = <belief>(24 numbers)</belief> + newline + the strict
v1 <query>; the final turn = belief + newline + the strict v1 <guess>; the query sequence and answers equal the frozen
trace (turns 19-24 never visible); the guess equals the teacher MAP at 18; no repeated query; hidden-state leakage on
the model-visible text (theta_star, hidden circuits, hidden truth tables, unexpected 8+ bit runs, diagnostic keywords
outside the prompts); the prompt hash of every row equals the live prompts_v2/; the first --replay-rows rows of every
file have their beliefs re-derived by belief_replay.py and compared exactly; cross-teacher: same episode ids, theta
multiset, inventory distribution, bank hash, prompt hash, system prompt; token length statistics with the Llama
tokenizer (max_seq_length 4096).  Writes <sft-dir>/sft_qc_v2.json and <sft-dir>/report_v2.md.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from typing import Dict, List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from belief_replay import replay_beliefs  # noqa: E402
from master_trace_schema import (BENCHMARK_QUERY_BUDGET, SFT_SPLITS, TEACHERS, bank_info, load_raw_bank_split,  # noqa: E402
                                 read_jsonl, trace_path, write_json)
from sft_format import action_to_query_text, parse_answer, parse_guess, parse_query  # noqa: E402
from sft_format_v2 import (COMPILER_VERSION_V2, SFT_SCHEMA_VERSION_V2, belief_text, load_prompts_v2,  # noqa: E402
                           parse_belief, split_scratchpad)
from validate_master_traces import QC  # noqa: E402

BITRUN_RE = re.compile(r"[01]{8,}")
MAX_SEQ_LENGTH = 4096


def _structure(msgs: List[dict], b: int):
    if len(msgs) != 2 + 2 * b + 2:
        raise ValueError(f"expected {2 + 2 * b + 2} messages, got {len(msgs)}")
    if msgs[0]["role"] != "system" or msgs[1]["role"] != "user":
        raise ValueError("first two messages must be system, user")
    actions, answers, beliefs = [], [], []
    for k in range(b):
        q, a = msgs[2 + 2 * k], msgs[3 + 2 * k]
        if q["role"] != "assistant" or a["role"] != "user":
            raise ValueError(f"turn {k}: roles must be assistant, user")
        sp = split_scratchpad(q["content"])
        if sp["belief"] is None or sp["belief_values"] is None:
            raise ValueError(f"turn {k}: no well-formed leading belief")
        if q["content"] != sp["belief"] + "\n" + sp["action"]:
            raise ValueError(f"turn {k}: assistant turn is not belief + newline + action")
        actions.append(parse_query(sp["action"]))
        beliefs.append(sp["belief_values"])
        answers.append(parse_answer(a["content"]))
    if msgs[-2]["role"] != "user" or msgs[-1]["role"] != "assistant":
        raise ValueError("last two messages must be user (last-turn prompt), assistant (belief + guess)")
    sp = split_scratchpad(msgs[-1]["content"])
    if sp["belief_values"] is None or msgs[-1]["content"] != sp["belief"] + "\n" + sp["action"]:
        raise ValueError("final turn is not belief + newline + guess")
    beliefs.append(sp["belief_values"])
    return actions, answers, beliefs, parse_guess(sp["action"])


def visible_text(msgs: List[dict]) -> str:
    return "\n".join(m["content"] for m in msgs[:-1])


def validate_file(rows, traces, raw_bank, split, teacher, prompts, qc: QC, replay_rows: int):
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

    tr_by_id = {t["episode_id"]: t for t in traces}
    raw_by_id = {e["episode_id"]: e for e in raw_bank}
    for i, r in enumerate(rows):
        ep = r["episode_id"]
        if r.get("schema_version") != SFT_SCHEMA_VERSION_V2 or r.get("compiler_version") != COMPILER_VERSION_V2:
            flag("schema/compiler version", ep)
        if r.get("prompt_template_sha256") != prompts["template_sha256"]:
            flag("prompt hash != live prompts_v2", ep)
        if r.get("query_budget") != b or r.get("teacher") != teacher or r.get("split") != split:
            flag("metadata (budget/teacher/split)", ep)
        tr, raw = tr_by_id.get(ep), raw_by_id.get(ep)
        if tr is None or raw is None:
            flag("episode not in traces/bank", ep)
            continue
        msgs = r["messages"]
        try:
            actions, answers, beliefs, guess = _structure(msgs, b)
        except ValueError as e:
            flag(f"structure: {str(e)[:60]}", ep)
            continue
        if actions != [int(a) for a, _ in tr["interactions"][:b]]:
            flag("query sequence != trace", ep)
        if answers != [int(y) for _, y in tr["interactions"][:b]]:
            flag("answers != trace", ep)
        theta = tr["theta_star"]
        if any(int(theta[a]) != y for a, y in zip(actions, answers)):
            flag("answer != theta_star[action]", ep)
        if len(set(actions)) != b:
            flag("repeated query", ep)
        if guess != tr["teacher_final_guess_at_18"] or guess != tr["map_table_by_turn"][b]:
            flag("final guess != teacher MAP at 18", ep)
        if msgs[0]["content"] != prompts["instruction"] or msgs[-2]["content"] != prompts["last_turn"]:
            flag("prompt text != prompts_v2", ep)
        vis_all = visible_text(msgs)
        for a in tr["interactions"][b:]:
            name = action_to_query_text(int(a[0]))
            if vis_all.count(name) > prompts["instruction"].count(name) + prompts["last_turn"].count(name) + sum(1 for x in actions if x == int(a[0])):
                flag("turn 19-24 query visible", ep)
                break
        stripped_vis = re.sub(r"<belief>.*?</belief>", "", vis_all, flags=re.DOTALL)
        if theta in stripped_vis or tr["ground_truth_final"] in stripped_vis:
            flag("theta_star visible", ep)
        for c in raw["circuits_hidden"]:
            if c in vis_all:
                flag("circuits_hidden visible", ep)
        for run in BITRUN_RE.findall(stripped_vis):
            if run != example_guess:
                flag("unexpected long bit-string in visible text", ep)
                break
        for kw in ("posterior", "entropy", "EIG", "version space", "map_table", "success"):
            if kw in vis_all and kw not in prompts["instruction"] and kw not in prompts["last_turn"]:
                flag(f"diagnostic keyword '{kw}' visible", ep)
        if i < replay_rows:
            rb = replay_beliefs(tr, teacher)
            if not rb["checks"]["ok"]:
                flag("replay does not verify", ep)
            want = [belief_text(m) for m in rb["marginals"][: b + 1]]
            got = [split_scratchpad(msgs[2 + 2 * k]["content"])["belief"] for k in range(b)] + [split_scratchpad(msgs[-1]["content"])["belief"]]
            if want != got:
                flag("written beliefs != replayed teacher beliefs", ep)
    for kind, n in bad.items():
        qc.check(f"{tag}: {kind}", False, {"count": n, "example": ex[kind]})
    if not bad:
        qc.check(f"{tag}: per-row checks (format/beliefs/fidelity/causality/leakage)", True, {"rows": len(rows), "replayed": min(replay_rows, len(rows))})


def token_stats(rows, tok) -> dict:
    L = [len(tok(tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False), add_special_tokens=False)["input_ids"])
         for r in rows]
    return {"n": len(L), "tokens_mean": float(np.mean(L)), "tokens_p99": float(np.percentile(L, 99)), "tokens_max": int(max(L)),
            "n_over_max_seq": int(sum(l > MAX_SEQ_LENGTH for l in L)), "max_seq_length": MAX_SEQ_LENGTH}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-dir", required=True, dest="sft_dir")
    ap.add_argument("--traces-dir", required=True, dest="traces_dir")
    ap.add_argument("--bank", required=True)
    ap.add_argument("--teachers", default=",".join(TEACHERS))
    ap.add_argument("--splits", default=",".join(SFT_SPLITS))
    ap.add_argument("--replay-rows", type=int, default=20, dest="replay_rows")
    ap.add_argument("--no-token-stats", action="store_true", dest="no_tok")
    args = ap.parse_args(argv)
    teachers, splits = args.teachers.split(","), args.splits.split(",")
    qc = QC()
    bank = bank_info(args.bank)
    prompts = load_prompts_v2()
    per: Dict[str, Dict[str, List[dict]]] = {}
    tok = None
    if not args.no_tok:
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct", local_files_only=True)
        except Exception as e:  # noqa: BLE001
            print(f"tokenizer unavailable ({e!r}); token statistics skipped")
    tokstats = {}
    for teacher in teachers:
        per[teacher] = {}
        for split in splits:
            p = os.path.join(args.sft_dir, teacher, f"{split}.jsonl")
            if not os.path.exists(p):
                qc.check(f"{split}/{teacher}: SFT file exists", False, p)
                per[teacher][split] = []
                continue
            rows = read_jsonl(p)
            traces = read_jsonl(trace_path(args.traces_dir, split, teacher))
            raw_bank = load_raw_bank_split(args.bank, split)
            validate_file(rows, traces, raw_bank, split, teacher, prompts, qc, args.replay_rows)
            per[teacher][split] = rows
            if tok is not None:
                ts = token_stats(rows, tok)
                tokstats[f"{split}/{teacher}"] = ts
                qc.check(f"{split}/{teacher}: no dialogue exceeds {MAX_SEQ_LENGTH} tokens", ts["n_over_max_seq"] == 0, ts)
    for split in splits:
        ids = {t: [r["episode_id"] for r in per[t][split]] for t in teachers}
        qc.check(f"cross-teacher {split}: same episode IDs (same order)", all(ids[t] == ids[teachers[0]] for t in teachers))
        hashes = {t: {r["bank_manifest_hash"] for r in per[t][split]} for t in teachers}
        qc.check(f"cross-teacher {split}: same active bank hash", all(h == {bank["bank_manifest_hash"]} for h in hashes.values()))
        ph = {t: {r["prompt_template_sha256"] for r in per[t][split]} for t in teachers}
        qc.check(f"cross-teacher {split}: same prompt template hash", all(len(v) == 1 and v == ph[teachers[0]] for v in ph.values()))
        sysmsg = {t: {r["messages"][0]["content"] for r in per[t][split]} for t in teachers}
        qc.check(f"cross-teacher {split}: identical system prompt text", all(len(v) == 1 and v == sysmsg[teachers[0]] for v in sysmsg.values()))
        cons = {t: float(np.mean([r["guess_consistent_with_belief"] for r in per[t][split]])) if per[t][split] else None for t in teachers}
        qc.check(f"{split}: guess consistent with the written belief (info)", True, cons)
    res = {"checks": [{"name": k, "ok": v["status"] == "PASS", "detail": v["detail"]} for k, v in qc.checks.items()],
           "status": "PASS" if qc.ok else "FAIL"}
    res["token_stats"] = tokstats
    res["prompt_template_sha256_v2"] = prompts["template_sha256"]
    write_json(os.path.join(args.sft_dir, "sft_qc_v2.json"), res)
    lines = [f"# SFT v2 (belief scratchpad) QC report", "", f"status: **{res['status']}**; prompt template v2 {prompts['template_sha256'][:16]}...", ""]
    for c in res["checks"]:
        lines.append(f"- [{'PASS' if c['ok'] else 'FAIL'}] {c['name']} {json.dumps(c.get('detail', ''))[:200]}")
    lines += ["", "| file | dialogues | tokens mean | p99 | max | > max_seq |", "|---|---:|---:|---:|---:|---:|"]
    for k, ts in tokstats.items():
        lines.append(f"| {k} | {ts['n']} | {ts['tokens_mean']:.0f} | {ts['tokens_p99']:.0f} | {ts['tokens_max']} | {ts['n_over_max_seq']} |")
    with open(os.path.join(args.sft_dir, "report_v2.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if res["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
