"""v2 SFT dataset QC (v2 plan section 6.3) -- the v1 checks (structure, fidelity to the trace, causality, leakage,
cross-teacher) applied to the action after the scratchpad, plus the scratchpad checks: belief = round(theta_hat, 2),
8 entries in [0, 0.9]; scores = written belief . unseen rows (exact string), 40 titles in listed order;
recommendation = teacher's; scores-consistency rate >= 0.95 (hard); belief != theta_star (leakage).

    MTP_OFFLINE=1 python validate_sft_dataset_v2.py --sft-dir data/movie_recommendation/sft/movie_sft_v2 \
        --traces-dir data/movie_recommendation/master_traces --bank data/movie_recommendation/episode_bank_main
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

from master_trace_schema import (BUDGET, SFT_SPLITS, TEACHERS, bank_info, load_raw_bank_split,  # noqa: E402
                                 official_manifest_info, read_jsonl, sha256_file, trace_path, write_json)
from movie_task import PUBLIC_FIELDS, answer_for_pair, normalize_title, theta_key, utilities  # noqa: E402
from sft_format import config_message, expected_message_count, parse_answer, parse_question, parse_recommendation  # noqa: E402
from sft_format_v2 import (COMPILER_VERSION_V2, SFT_SCHEMA_VERSION_V2, VARIANTS, belief_text, final_is_consistent,  # noqa: E402
                           load_prompts_v2, parse_belief, parse_scores, round_belief, scores_from_belief, scores_text,
                           split_scratchpad)
from validate_master_traces import QC  # noqa: E402
from validate_sft_dataset import FORBIDDEN_WORDS, _theta_strings, cross_teacher_checks  # noqa: E402

MIN_CONSISTENT_RATE = 0.95
MAX_BELIEF_EQUALS_THETA_RATE = 0.005


def _structure_v2(msgs: List[dict], seen: List[str], unseen: List[str], variant: str):
    n = expected_message_count(BUDGET)
    if len(msgs) != n:
        raise ValueError(f"expected {n} messages, got {len(msgs)}")
    if msgs[0]["role"] != "system" or msgs[1]["role"] != "user":
        raise ValueError("first two messages must be system, user")
    qs, ans, beliefs = [], [], []
    for k in range(BUDGET):
        q, a = msgs[2 + 2 * k], msgs[3 + 2 * k]
        if q["role"] != "assistant" or a["role"] != "user":
            raise ValueError(f"turn {k}: roles must be assistant, user")
        sp = split_scratchpad(q["content"])
        if variant == "v2":
            if sp["belief"] is None or sp["scores"] is not None:
                raise ValueError(f"turn {k}: question turn must be <belief> + <question>")
            beliefs.append(parse_belief(sp["belief"]))
            if q["content"] != sp["belief"] + "\n" + sp["action"]:
                raise ValueError(f"turn {k}: question turn layout")
        else:
            if sp["belief"] is not None or sp["scores"] is not None:
                raise ValueError(f"turn {k}: v2a question turns carry no scratchpad")
        qs.append(parse_question(sp["action"], seen))
        ans.append(parse_answer(a["content"]))
    if msgs[-2]["role"] != "user" or msgs[-1]["role"] != "assistant":
        raise ValueError("last two messages must be user (last-turn prompt), assistant (final)")
    sp = split_scratchpad(msgs[-1]["content"])
    if sp["belief"] is None or sp["scores"] is None:
        raise ValueError("final turn must be <belief> + <scores> + <recommend>")
    if msgs[-1]["content"] != sp["belief"] + "\n" + sp["scores"] + "\n" + sp["action"]:
        raise ValueError("final turn layout")
    final_belief = parse_belief(sp["belief"])
    scores = parse_scores(sp["scores"], unseen)
    rec = parse_recommendation(sp["action"])
    return qs, ans, beliefs, final_belief, scores, rec


def validate_file_v2(rows: List[dict], traces: List[dict], raw_bank: List[dict], split: str, teacher: str, prompts: dict,
                     off: dict, qc: QC, variant: str):
    tag = f"{split}/{teacher}"
    qc.check(f"{tag}: row count == traces == bank split", len(rows) == len(traces) == len(raw_bank),
             {"sft": len(rows), "traces": len(traces), "bank": len(raw_bank)})
    bad: Counter = Counter()
    ex: Dict[str, str] = {}
    n_cons = n_theta_eq = 0

    def flag(kind, ep):
        bad[kind] += 1
        ex.setdefault(kind, ep)

    for i, r in enumerate(rows):
        ep = r.get("episode_id", f"#{i}")
        tr = traces[i] if i < len(traces) else None
        raw = raw_bank[i] if i < len(raw_bank) else None
        if r.get("schema_version") != SFT_SCHEMA_VERSION_V2 or r.get("compiler_version") != COMPILER_VERSION_V2 or r.get("variant") != variant:
            flag("schema/compiler/variant", ep)
        if r.get("prompt_template_sha256") != prompts["template_sha256"]:
            flag("prompt template hash (v2)", ep)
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
            qs, ans, beliefs, final_belief, scores, rec = _structure_v2(msgs, seen, unseen, variant)
        except ValueError as e:
            flag(f"chat structure: {str(e)[:60]}", ep)
            continue
        if msgs[0]["content"] != prompts["instruction"] or msgs[-2]["content"] != prompts["last_turn"]:
            flag("prompt text differs from prompts_v2", ep)
        if msgs[1]["content"] != config_message({k: raw[k] for k in PUBLIC_FIELDS}):
            flag("configuration message != whitelist rendering of the bank row", ep)
        # fidelity to the trace (actions)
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
        if rec != tr["teacher_recommendation_title"] or rec != unseen[tr["teacher_recommendation_idx"]]:
            flag("recommendation != teacher recommendation", ep)
        # scratchpad fidelity: belief == round(theta_hat, 2) (exact text), scores == written belief . x (exact text)
        th = tr["theta_hat_by_turn"]
        if variant == "v2":
            for k in range(BUDGET):
                if msgs[2 + 2 * k]["content"].split("\n")[0] != belief_text(th[k]):
                    flag("question belief != round(theta_hat_by_turn[t], 2)", ep)
                    break
        if msgs[-1]["content"].split("\n")[0] != belief_text(th[BUDGET]):
            flag("final belief != round(theta_hat_by_turn[10], 2)", ep)
        if msgs[-1]["content"].split("\n")[1] != scores_text(unseen, scores_from_belief(final_belief, raw["unseen_movies_attribute_scores"])):
            flag("scores line != written belief . unseen rows", ep)
        n_cons += final_is_consistent(msgs[-1]["content"], unseen)
        if r.get("scores_consistent") != final_is_consistent(msgs[-1]["content"], unseen):
            flag("scores_consistent metadata wrong", ep)
        # causality (as v1): a question sentence must not appear before it is asked
        for k in range(BUDGET):
            prefix = "\n".join(m["content"] for m in msgs[: 2 + 2 * k])
            sentence = split_scratchpad(msgs[2 + 2 * k]["content"])["action"]
            earlier = {tuple(sorted(q)) for q in qs[:k]}
            if sentence in prefix and tuple(sorted(qs[k])) not in earlier:
                flag("future question visible before it is asked", ep)
                break
        # leakage: theta_star / true utilities / forbidden words on model-visible text
        vis = "\n".join(m["content"] for m in msgs[:-1]) + "\n" + "\n".join(msgs[-1]["content"].split("\n")[:2])
        if any(s in vis for s in _theta_strings(theta)):
            flag("theta_star visible", ep)
        if round_belief(final_belief) == [round(float(x), 2) for x in theta]:
            n_theta_eq += 1
        for u in list(raw["u_seen"]) + list(raw["u_unseen"]):
            if f"{u:.4f}" in vis or f"{u:.3f}" in vis:
                flag("true utility value visible", ep)
                break
        low_ins = (prompts["instruction"] + prompts["last_turn"]).lower()
        for w in FORBIDDEN_WORDS:
            if w.lower() in vis.lower() and w.lower() not in low_ins:
                flag(f"forbidden keyword '{w}' visible", ep)
        if any(normalize_title(t) in off["official_title_set"] for t in seen + unseen):
            flag("official title in messages", ep)
    for kind, n in bad.items():
        qc.check(f"{tag}: {kind}", False, {"count": n, "example": ex[kind]})
    if not bad:
        qc.check(f"{tag}: per-row checks (format/fidelity/scratchpad/causality/leakage)", True, {"rows": len(rows)})
    rate = n_cons / max(len(rows), 1)
    qc.check(f"{tag}: recommendation == argmax of the written scores in >= {MIN_CONSISTENT_RATE:.2f} of rows",
             rate >= MIN_CONSISTENT_RATE, {"rate": round(rate, 4), "rows": len(rows)})
    qc.check(f"{tag}: final belief equals theta_star (2 dp) in < {MAX_BELIEF_EQUALS_THETA_RATE} of rows (no leakage)",
             n_theta_eq / max(len(rows), 1) < MAX_BELIEF_EQUALS_THETA_RATE, {"count": n_theta_eq, "rows": len(rows)})


def validate_all_v2(sft_dir: str, traces_dir: str, bank_dir: str, teachers: List[str], splits: List[str],
                    variant: str, official_path=None) -> dict:
    qc = QC()
    bank = bank_info(bank_dir)
    off = official_manifest_info(official_path)
    prompts = load_prompts_v2()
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
            validate_file_v2(rows, traces, raw, split, teacher, prompts, off, qc, variant)
            qc.check(f"{split}/{teacher}: episode IDs == bank split", [r["episode_id"] for r in rows] == [r["episode_id"] for r in raw])
            theta_by_split.setdefault(split, set()).update(theta_key(r["theta_star"]) for r in raw)
            per[teacher][split] = rows
    if "train" in theta_by_split and "val" in theta_by_split:
        qc.check("split integrity: no theta_star crosses train <-> val (SFT)", not (theta_by_split["train"] & theta_by_split["val"]))
    if all(per[t].get(s) for t in teachers for s in splits):
        cross_teacher_checks(teachers, splits, bank, qc, per)
    return {"status": "PASS" if qc.ok else "FAIL", "variant": variant, "n_checks": len(qc.checks),
            "n_failed": len(qc.failures), "failures": qc.failures, "bank": bank,
            "prompts": {k: v for k, v in prompts.items() if k not in ("instruction", "last_turn")},
            "files": files, "checks": qc.checks}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-dir", required=True, dest="sft_dir")
    ap.add_argument("--traces-dir", required=True, dest="traces_dir")
    ap.add_argument("--bank", default=os.path.join(HERE, "data", "movie_recommendation", "episode_bank_main"))
    ap.add_argument("--teachers", default=",".join(TEACHERS))
    ap.add_argument("--splits", default=",".join(SFT_SPLITS))
    ap.add_argument("--variant", default="v2", choices=list(VARIANTS))
    ap.add_argument("--official", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    res = validate_all_v2(args.sft_dir, args.traces_dir, args.bank, args.teachers.split(","), args.splits.split(","),
                          args.variant, args.official)
    out = args.out or os.path.join(args.sft_dir, "sft_qc.json")
    write_json(out, res)
    print(f"SFT v2 QC ({args.variant}): {res['status']} ({res['n_checks']} checks, {res['n_failed']} failed) -> {out}")
    for f in res["failures"]:
        print("  FAIL", f)
    return 0 if res["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
