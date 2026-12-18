"""SFT dataset QC (plan sections 15.2-15.3) -- hard checks, non-zero exit on failure.

    MTP_OFFLINE=1 python validate_sft_dataset.py --sft-dir data/movie_recommendation/sft/movie_sft_v1 \
        --traces-dir data/movie_recommendation/master_traces --bank data/movie_recommendation/episode_bank_main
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

from master_trace_schema import (BUDGET, SFT_SPLITS, TEACHERS, bank_info, load_raw_bank_split,  # noqa: E402
                                 official_manifest_info, read_jsonl, sha256_file, trace_path, write_json)
from movie_task import PUBLIC_FIELDS, answer_for_pair, normalize_title, theta_key, utilities  # noqa: E402
from sft_format import (COMPILER_VERSION, SFT_SCHEMA_VERSION, config_message, expected_message_count,  # noqa: E402
                        load_prompts, parse_answer, parse_question, parse_recommendation, visible_text)
from validate_master_traces import QC  # noqa: E402

FORBIDDEN_WORDS = ("posterior", "entropy", "EIG", "regret", "utility", "PRIVATE", "theta", "particle", "hidden weights")


def _structure(msgs: List[dict], seen_titles: List[str]):
    n = expected_message_count(BUDGET)
    if len(msgs) != n:
        raise ValueError(f"expected {n} messages, got {len(msgs)}")
    if msgs[0]["role"] != "system" or msgs[1]["role"] != "user":
        raise ValueError("first two messages must be system, user")
    qs, ans = [], []
    for k in range(BUDGET):
        q, a = msgs[2 + 2 * k], msgs[3 + 2 * k]
        if q["role"] != "assistant" or a["role"] != "user":
            raise ValueError(f"turn {k}: roles must be assistant, user")
        qs.append(parse_question(q["content"], seen_titles))
        ans.append(parse_answer(a["content"]))
    if msgs[-2]["role"] != "user" or msgs[-1]["role"] != "assistant":
        raise ValueError("last two messages must be user (last-turn prompt), assistant (recommendation)")
    return qs, ans, parse_recommendation(msgs[-1]["content"])


def _theta_strings(theta) -> List[str]:
    k = theta_key(theta)
    return [k, k.replace(",", ", "), "[" + k.replace(",", ", ") + "]"]


def validate_file(rows: List[dict], traces: List[dict], raw_bank: List[dict], split: str, teacher: str, prompts: dict,
                  off: dict, qc: QC, expect_final: str = "teacher"):
    tag = f"{split}/{teacher}"
    qc.check(f"{tag}: row count == traces == bank split", len(rows) == len(traces) == len(raw_bank),
             {"sft": len(rows), "traces": len(traces), "bank": len(raw_bank)})
    bad: Counter = Counter()
    ex: Dict[str, str] = {}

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
        if r.get("question_budget") != BUDGET or r.get("teacher") != teacher or r.get("split") != split:
            flag("metadata (budget/teacher/split)", ep)
        msgs = r.get("messages")
        if not isinstance(msgs, list) or not all(isinstance(m, dict) and set(m) == {"role", "content"} for m in msgs):
            flag("messages structure", ep)
            continue
        if tr is None or raw is None or tr["episode_id"] != ep or raw["episode_id"] != ep:
            flag("episode_id != trace/bank row", ep)
            continue
        seen = [normalize_title(t) for t in raw["seen_movies_names"]]
        unseen = [normalize_title(t) for t in raw["unseen_movies_names"]]
        try:
            qs, ans, rec = _structure(msgs, seen)
        except ValueError as e:
            flag(f"chat structure: {str(e)[:50]}", ep)
            continue
        if msgs[0]["content"] != prompts["instruction"] or msgs[-2]["content"] != prompts["last_turn"]:
            flag("prompt text differs from frozen template", ep)
        if msgs[1]["content"] != config_message({k: raw[k] for k in PUBLIC_FIELDS}):
            flag("configuration message != whitelist rendering of the bank row", ep)
        # fidelity to the trace
        exp_qs = [(seen[a], seen[b]) for a, b, _ in tr["interactions"]]
        if qs != exp_qs:
            flag("question sequence != trace interactions", ep)
        if ans != [x for _, _, x in tr["interactions"]]:
            flag("answers != trace answers", ep)
        theta = raw["theta_star"]
        u_seen = utilities(theta, raw["seen_movies_attribute_scores"])
        if tr["user_model"] == "deterministic" and any(x != answer_for_pair(u_seen[a], u_seen[b], tr["no_preference_eps"])
                                                       for (a, b, x) in tr["interactions"]):
            flag("answer != D1 rule (theta_star)", ep)
        if expect_final == "teacher" and rec != tr["teacher_recommendation_title"]:
            flag("recommendation != teacher recommendation", ep)
        if expect_final == "teacher" and rec != unseen[tr["teacher_recommendation_idx"]]:
            flag("recommendation != unseen[teacher idx]", ep)
        if rec not in unseen:
            flag("recommendation not an unseen title", ep)
        # causality: a question sentence must not appear before it is asked (unless the same pair was asked before)
        for k in range(BUDGET):
            prefix = "\n".join(m["content"] for m in msgs[: 2 + 2 * k])
            sentence = msgs[2 + 2 * k]["content"]
            earlier = {tuple(sorted(q)) for q in qs[:k]}
            if sentence in prefix and tuple(sorted(qs[k])) not in earlier:
                flag("future question visible before it is asked", ep)
                break
        # hidden-state leakage on model-visible text
        vis = visible_text(msgs)
        if any(s in vis for s in _theta_strings(theta)):
            flag("theta_star visible", ep)
        for u in list(raw["u_seen"]) + list(raw["u_unseen"]):
            if f"{u:.4f}" in vis or f"{u:.3f}" in vis:
                flag("utility value visible", ep)
                break
        low_ins = (prompts["instruction"] + prompts["last_turn"]).lower()
        for w in FORBIDDEN_WORDS:
            if w.lower() in vis.lower() and w.lower() not in low_ins:
                flag(f"forbidden keyword '{w}' visible", ep)
        if any(normalize_title(t) in off["official_title_set"] for t in seen + unseen):
            flag("official title in messages", ep)
        if msgs[-1]["content"] != f"<recommend>{rec}</recommend>":
            flag("final message not a bare recommendation", ep)
    for kind, n in bad.items():
        qc.check(f"{tag}: {kind}", False, {"count": n, "example": ex[kind]})
    if not bad:
        qc.check(f"{tag}: per-row checks (format/fidelity/causality/leakage)", True, {"rows": len(rows)})


def cross_teacher_checks(teachers: List[str], splits: List[str], bank: dict, qc: QC, per: Dict[str, Dict[str, List[dict]]]):
    for split in splits:
        ids = {t: [r["episode_id"] for r in per[t][split]] for t in teachers}
        qc.check(f"cross-teacher {split}: same episode IDs (same order)", all(ids[t] == ids[teachers[0]] for t in teachers))
        cfg = {t: [r["messages"][1]["content"] for r in per[t][split]] for t in teachers}
        qc.check(f"cross-teacher {split}: identical configuration messages per episode", all(cfg[t] == cfg[teachers[0]] for t in teachers))
        hashes = {t: {r["bank_manifest_hash"] for r in per[t][split]} for t in teachers}
        qc.check(f"cross-teacher {split}: same active bank hash", all(h == {bank["bank_manifest_hash"]} for h in hashes.values()))
        reps = {t: Counter(r["replicate_id"] for r in per[t][split]) for t in teachers}
        qc.check(f"cross-teacher {split}: same replicate count", all(reps[t] == reps[teachers[0]] for t in teachers) and set(reps[teachers[0]]) == {0})
        ph = {t: {r["prompt_template_sha256"] for r in per[t][split]} for t in teachers}
        qc.check(f"cross-teacher {split}: same prompt template hash", all(len(v) == 1 and v == ph[teachers[0]] for v in ph.values()))
        ver = {t: {(r["schema_version"], r["compiler_version"], r["question_budget"], r["user_model"]) for r in per[t][split]} for t in teachers}
        qc.check(f"cross-teacher {split}: same schema/compiler/budget/user model",
                 all(len(v) == 1 and v == ver[teachers[0]] for v in ver.values()))
        counts = {t: len(per[t][split]) for t in teachers}
        qc.check(f"cross-teacher {split}: same number of dialogues", len(set(counts.values())) == 1, counts)


def validate_all(sft_dir: str, traces_dir: str, bank_dir: str, teachers: List[str], splits: List[str],
                 official_path=None, expect_final: str = "teacher") -> dict:
    qc = QC()
    bank = bank_info(bank_dir)
    off = official_manifest_info(official_path)
    prompts = load_prompts()
    per: Dict[str, Dict[str, List[dict]]] = {}
    files = {}
    theta_by_split: Dict[str, set] = {}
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
            validate_file(rows, traces, raw, split, teacher, prompts, off, qc, expect_final)
            qc.check(f"{split}/{teacher}: episode IDs == bank split", [r["episode_id"] for r in rows] == [r["episode_id"] for r in raw])
            theta_by_split.setdefault(split, set()).update(theta_key(r["theta_star"]) for r in raw)
            per[teacher][split] = rows
    if "train" in theta_by_split and "val" in theta_by_split:
        qc.check("split integrity: no theta_star crosses train <-> val (SFT)", not (theta_by_split["train"] & theta_by_split["val"]))
    if all(per[t].get(s) for t in teachers for s in splits):
        cross_teacher_checks(teachers, splits, bank, qc, per)
    return {"status": "PASS" if qc.ok else "FAIL", "n_checks": len(qc.checks), "n_failed": len(qc.failures),
            "failures": qc.failures, "bank": bank,
            "prompts": {k: v for k, v in prompts.items() if k not in ("instruction", "last_turn")},
            "files": files, "checks": qc.checks}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-dir", required=True, dest="sft_dir")
    ap.add_argument("--traces-dir", required=True, dest="traces_dir")
    ap.add_argument("--bank", default=os.path.join(HERE, "data", "movie_recommendation", "episode_bank_main"))
    ap.add_argument("--teachers", default=",".join(TEACHERS))
    ap.add_argument("--splits", default=",".join(SFT_SPLITS))
    ap.add_argument("--official", default=None)
    ap.add_argument("--expect-final", default="teacher", choices=["teacher", "ground_truth"], dest="expect_final")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    res = validate_all(args.sft_dir, args.traces_dir, args.bank, args.teachers.split(","), args.splits.split(","),
                       args.official, args.expect_final)
    out = args.out or os.path.join(args.sft_dir, "sft_qc.json")
    write_json(out, res)
    print(f"SFT QC: {res['status']} ({res['n_checks']} checks, {res['n_failed']} failed) -> {out}")
    for f in res["failures"]:
        print("  FAIL", f)
    return 0 if res["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
