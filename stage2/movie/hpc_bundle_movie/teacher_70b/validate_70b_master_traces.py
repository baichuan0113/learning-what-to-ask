"""70B Master Trace QC (plan sections 12.5, 16.3) -- hard checks, non-zero exit on failure.

    python teacher_70b/validate_70b_master_traces.py --config teacher_70b/configs/llama31_70b_instruct_teacher.yaml

Requires per split: exact frozen row count, same episode IDs / theta_star / public fields /
set_id / user_id as the bank (and the same episode IDs and theta_star as the Bayesian
reference traces when present), same bank manifest hash, one teacher model/revision/seed/
prompt/decoding condition, 10 valid non-repeated questions per trajectory whose raw outputs
are the canonical legal strings (valid-question rate 1.000 REQUIRED), answers recomputed with
the D1 rule, pair utilities recomputed, one legal recommendation whose index and title agree,
Success@10 / top1 / rank / norm rank / norm regret recomputed, metrics_by_turn /
theta_hat_by_turn in the documented LLM layout, rates recomputed, particle-EIG diagnostics
present with the frozen reference config and in range, zero hidden-state leakage into the
model-visible transcript, zero official-test overlap, split integrity.  No episode may be
dropped because the teacher performed poorly.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from typing import Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from common import (SCHEMA_VERSION, load_config, reference_trace_file, reports_dir, resolve, sha256_file,  # noqa: E402
                    trace_file)
from master_trace_schema import (BUDGET, DIAG_FIELDS, REQUIRED_FIELDS, SEED_STRIDE, STAGE1_METRICS, bank_info,  # noqa: E402
                                 load_raw_bank_split, official_manifest_info, read_jsonl, write_json)
from movie_task import (N_SEEN, N_UNSEEN, PUBLIC_FIELDS, answer_for_pair, normalize_title, optimal_unseen,  # noqa: E402
                        score_recommendation, table_hash, theta_key, utilities)
from sft_format import build_messages, load_prompts, question_text, recommend_text, visible_text  # noqa: E402
from validate_master_traces import QC  # noqa: E402
from validate_sft_dataset import FORBIDDEN_WORDS, _theta_strings  # noqa: E402


def validate_split(cfg: dict, split: str, qc: QC, bank: dict, bank_dir: str, off: dict, prompts: dict, files: dict,
                   traces_dir: Optional[str], allow_missing_reference: bool, allow_missing_diagnostics: bool,
                   diag_particles: int, limit: Optional[int], check_reference: bool = True) -> List[dict]:
    tag = f"{split}/{cfg['teacher_name']}"
    p = os.path.join(traces_dir, split, f"{cfg['teacher_name']}.jsonl") if traces_dir else trace_file(cfg, split)
    if not os.path.exists(p):
        qc.check(f"{tag}: trace file exists", False, p)
        return []
    recs = read_jsonl(p)
    raw = load_raw_bank_split(bank_dir, split)
    if limit is not None:
        raw = raw[:limit]
    files[tag] = {"path": os.path.abspath(p), "sha256": sha256_file(p), "records": len(recs)}
    qc.check(f"{tag}: trace count == frozen bank split count", len(recs) == len(raw), {"traces": len(recs), "bank": len(raw)})
    ref_path = reference_trace_file(cfg, split)
    ref = read_jsonl(ref_path) if (check_reference and os.path.exists(ref_path)) else None
    if not check_reference:
        # smoke runs roll the debug bank, which has no Bayesian reference traces; pairing against the main bank's reference
        # would compare different episodes (T70 523819).  The full run always checks the pairing.
        qc.check(f"{tag}: Bayesian reference pairing", True, "skipped (smoke bank without Bayesian reference traces)")
    elif ref is None:
        qc.check(f"{tag}: Bayesian reference traces present ({os.path.relpath(ref_path, resolve('.'))})", allow_missing_reference,
                 "missing" + (" (allowed)" if allow_missing_reference else ""))
    else:
        if limit is not None:
            ref = ref[:limit]
        qc.check(f"{tag}: episode IDs == reference ({cfg['reference_teacher']}) traces (same order)",
                 [r["episode_id"] for r in recs] == [x["episode_id"] for x in ref], {"traces": len(recs), "reference": len(ref)})
        qc.check(f"{tag}: theta_star == reference traces", all(r["theta_star"] == x["theta_star"] for r, x in zip(recs, ref)) and len(recs) == len(ref))
    b = int(cfg["question_budget"])
    dec = cfg["decoding"]
    ce = cfg["engine"].get("constraint_engine", "trie_logits_processor")
    dg = cfg.get("diagnostics", {})
    exp_diag = {"n_particles": int(diag_particles or dg.get("n_particles", 200_000)), "seed": int(dg.get("seed", 0)), "tau": float(dg.get("tau", 0.1))}
    bad: Counter = Counter()
    ex: Dict[str, str] = {}
    low_ins = (prompts["instruction"] + prompts["last_turn"]).lower()

    def flag(kind, ep):
        bad[kind] += 1
        ex.setdefault(kind, ep)

    for i, r in enumerate(recs):
        ep = r.get("episode_id", f"#{i}")
        missing = [k for k in REQUIRED_FIELDS if k not in r]
        if missing:
            flag(f"missing required fields {missing[:3]}", ep)
            continue
        if r["schema_version"] != SCHEMA_VERSION:
            flag("schema_version", ep)
        if r["row_idx"] != i:
            flag("row_idx != file position", ep)
        rw = raw[i] if i < len(raw) else None
        if rw is None or rw["episode_id"] != ep:
            flag("episode_id != bank row", ep)
            continue
        if rw["theta_star"] != r["theta_star"]:
            flag("theta_star != bank", ep)
        if any(rw[k] != r[k] for k in PUBLIC_FIELDS):
            flag("public fields != bank", ep)
        if r["set_id"] != rw["set_id"] or r["user_id"] != rw["user_id"]:
            flag("set_id/user_id != bank", ep)
        if r["split"] != split or r["teacher"] != cfg["teacher_name"]:
            flag("split/teacher label", ep)
        if r["bank_manifest_hash"] != bank["bank_manifest_hash"] or r["bank_name"] != bank["bank_name"]:
            flag("bank hash/name mismatch", ep)
        if r["replicate_id"] != 0 or r["rollout_seed"] != SEED_STRIDE * r["row_idx"]:
            flag("replicate/seed convention", ep)
        if r.get("teacher_model") != cfg["teacher_model"] or r.get("teacher_revision") != cfg["teacher_revision"] \
                or r.get("teacher_seed") != int(cfg["teacher_seed"]):
            flag("teacher model/revision/seed", ep)
        if r.get("prompt_template_sha256") != prompts["template_sha256"]:
            flag("prompt template hash", ep)
        d = r.get("decoding", {})
        if d.get("question_constraint") != dec["question_constraint"] or d.get("final_constraint") != dec["final_constraint"] \
                or float(d.get("temperature", 1)) != 0.0 or d.get("constraint_engine") != ce:
            flag("decoding policy", ep)
        tc = r["teacher_config"]
        if tc.get("model") != cfg["teacher_model"] or tc.get("decoding") != "greedy" or tc.get("belief") is not None:
            flag("teacher_config (model/greedy/belief)", ep)
        if r["question_budget"] != b or r["user_model"] != cfg["user_model"] or float(r["no_preference_eps"]) != float(cfg["no_preference_eps"]):
            flag("budget / user_model / eps", ep)
        inter, turns = r["interactions"], r.get("turns", [])
        if len(inter) != b or len(r["pair_utilities"]) != b or len(r["valid_by_query"]) != b or len(r["repeated_by_query"]) != b or len(turns) != b:
            flag("interaction / turn length != 10", ep)
            continue
        theta = r["theta_star"]
        u_seen = utilities(theta, r["seen_movies_attribute_scores"])
        u_unseen = utilities(theta, r["unseen_movies_attribute_scores"])
        seen = [normalize_title(t) for t in r["seen_movies_names"]]
        unseen = [normalize_title(t) for t in r["unseen_movies_names"]]
        pairs_seen = set()
        ok_turns = True
        for k, (a, bb, ans) in enumerate(inter):
            t = turns[k]
            if a is None or bb is None or not (0 <= a < N_SEEN and 0 <= bb < N_SEEN and a != bb) or not r["valid_by_query"][k] or not t["valid"]:
                flag("invalid question (valid-question rate must be 1.000)", ep)
                ok_turns = False
                break
            pr = (min(a, bb), max(a, bb))
            if pr in pairs_seen or r["repeated_by_query"][k] or t["repeated"]:
                flag("repeated question (excluded by the constraint)", ep)
                ok_turns = False
                break
            pairs_seen.add(pr)
            if ans != answer_for_pair(u_seen[a], u_seen[bb], r["no_preference_eps"]):
                flag("answer != D1 rule", ep)
                ok_turns = False
                break
            pu = r["pair_utilities"][k]
            if abs(pu[0] - u_seen[a]) > 1e-9 or abs(pu[1] - u_seen[bb]) > 1e-9:
                flag("pair_utilities != recomputed", ep)
                ok_turns = False
                break
            if t["raw_teacher_output"].strip() != question_text(seen[a], seen[bb]) or (t["i"], t["j"], t["answer"]) != (a, bb, ans) \
                    or t["feedback"] != ans or t["turn"] != k + 1:
                flag("turn record != canonical legal string / interaction", ep)
                ok_turns = False
                break
            if dec["question_constraint"] == "choice" and not t["in_legal_set"]:
                flag("question output outside the constrained legal set", ep)
                ok_turns = False
                break
            if t["n_legal_strings"] != 2 * (N_SEEN * (N_SEEN - 1) // 2 - k):
                flag("n_legal_strings != 380 - 2k", ep)
                ok_turns = False
                break
        if not ok_turns:
            continue
        rec_idx = r["teacher_recommendation_idx"]
        if rec_idx is None or not (0 <= rec_idx < N_UNSEEN) or not r["final_parse_success"]:
            flag("teacher recommendation index invalid / final parse failure", ep)
            continue
        if unseen[rec_idx] != r["teacher_recommendation_title"]:
            flag("recommendation title != index", ep)
        if r["raw_final_output"].strip() != recommend_text(unseen[rec_idx]):
            flag("raw final output != canonical legal string", ep)
        if dec["final_constraint"] == "choice" and not r.get("final_in_legal_set"):
            flag("final output outside the constrained legal set", ep)
        sc = score_recommendation(u_unseen, rec_idx)
        if sc["success"] != r["success_at_10"] or sc["top1_stage1"] != r["top1_stage1_at_10"] or sc["rank"] != r["rank_at_10"] \
                or abs(sc["norm_rank"] - r["norm_rank_at_10"]) > 1e-12 or abs(sc["norm_regret"] - r["norm_regret_at_10"]) > 1e-9:
            flag("final metrics != recomputed", ep)
        best, umax = optimal_unseen(u_unseen)
        if best != r["best_unseen_idx"] or abs(umax - r["best_unseen_utility"]) > 1e-9:
            flag("best_unseen != recomputed", ep)
        mb = r["metrics_by_turn"]
        if any(len(mb.get(m, [])) != b + 1 for m in STAGE1_METRICS) or len(r["theta_hat_by_turn"]) != b + 1:
            flag("by-turn metric length != 11", ep)
        elif mb["top1"][b] is None or bool(mb["top1"][b]) != r["top1_stage1_at_10"] or mb["regret"][b] is None \
                or abs(float(mb["regret"][b]) - r["norm_regret_at_10"]) > 1e-9:
            flag("metrics_by_turn[10] top1/regret != final metrics", ep)
        elif any(v is not None for m in STAGE1_METRICS for v in mb[m][:b]) or any(v is not None for v in r["theta_hat_by_turn"]) \
                or any(mb[m][b] is not None for m in STAGE1_METRICS if m not in ("top1", "regret")):
            flag("LLM layout: earlier turns / belief metrics must be null", ep)
        rates = r["rates"]
        if abs(rates["valid_question_rate"] - 1.0) > 1e-12 or abs(rates["repeated_question_rate"]) > 1e-12 \
                or rates["distinct_pairs"] != b or abs(rates["no_preference_rate"] - np.mean([x == "No Preference" for _, _, x in inter])) > 1e-9:
            flag("rates != recomputed", ep)
        if r["n_invalid_questions"] != 0 or r["n_repeated_questions"] != 0 or not r["raw_outputs_canonical"]:
            flag("invalid/repeat counters / canonical flag", ep)
        if r.get("raw_outputs") != [t["raw_teacher_output"] for t in turns] + [r["raw_final_output"]]:
            flag("raw_outputs != turns", ep)
        # diagnostics (post-hoc reference posterior)
        if "diagnostics" not in r:
            if not allow_missing_diagnostics:
                flag("diagnostics missing", ep)
        else:
            dd = r["diagnostics"]
            if any(k not in dd for k in DIAG_FIELDS):
                flag("diagnostics fields missing", ep)
            elif len(dd["ref_p_best_by_turn"]) != b + 1 or any(len(dd[k]) != b for k in DIAG_FIELDS if k.endswith("_by_query")):
                flag("diagnostics length", ep)
            elif any(v < -1e-9 for v in dd["ref_eig_regret_nats_by_query"]) or any(not (0 <= v <= 1 + 1e-9) for v in dd["ref_p_best_by_turn"]) \
                    or any(v < -1e-9 for v in dd["ref_eig_chosen_nats_by_query"]) or any(v < -1e-9 for v in dd["ref_eig_max_nats_by_query"]):
                flag("diagnostics out of range", ep)
            elif any(dd["ref_config"].get(k) != v for k, v in exp_diag.items() if k != "tau") or abs(dd["ref_config"].get("tau", -1) - exp_diag["tau"]) > 1e-12:
                flag("diagnostics ref_config != frozen reference config", ep)
        # official leakage
        if theta_key(theta) in off["official_theta_set"]:
            flag("theta_star in official set", ep)
        if table_hash(r["seen_movies_attribute_scores"], r["unseen_movies_attribute_scores"]) in off["official_table_set"]:
            flag("score table in official set", ep)
        if any(t in off["official_title_set"] for t in seen + unseen):
            flag("official title used", ep)
        # hidden-state leakage on the model-visible transcript (rebuilt exactly as SFT will see it) and in the raw outputs
        msgs = build_messages(prompts, {k: r[k] for k in PUBLIC_FIELDS}, inter, rec_idx)
        vis = visible_text(msgs)
        if any(s in vis for s in _theta_strings(theta)):
            flag("theta_star visible", ep)
        for u in list(u_seen) + list(u_unseen):
            if f"{u:.4f}" in vis or f"{u:.3f}" in vis:
                flag("utility value visible", ep)
                break
        for w in FORBIDDEN_WORDS:
            if w.lower() in vis.lower() and w.lower() not in low_ins:
                flag(f"forbidden keyword '{w}' visible", ep)
        raw_all = "\n".join(r["raw_outputs"])
        if any(s in raw_all for s in _theta_strings(theta)):
            flag("theta_star in raw teacher output", ep)
    for kind, n in bad.items():
        qc.check(f"{tag}: {kind}", False, {"count": n, "example": ex[kind]})
    if not bad:
        qc.check(f"{tag}: per-record checks (pairing/schema/questions/answers/final/metrics/diagnostics/leakage/official)", True,
                 {"records": len(recs)})
    uni = {k: {str(r.get(k)) for r in recs} for k in ("teacher_model", "teacher_revision", "teacher_seed", "prompt_template_sha256", "bank_manifest_hash", "user_model")}
    qc.check(f"{tag}: one teacher model/revision/seed/prompt/bank/user model across all records", all(len(v) == 1 for v in uni.values()),
             {k: sorted(v)[:2] for k, v in uni.items()})
    qc.check(f"{tag}: episode IDs == bank split (same order)", [r["episode_id"] for r in recs] == [x["episode_id"] for x in raw])
    qc.check(f"{tag}: no episode dropped (success and failure episodes both retained)", len(recs) == len(raw),
             {"n_success": int(sum(r["success_at_10"] for r in recs)), "n": len(recs)})
    return recs


def validate_all(cfg: dict, traces_dir: Optional[str] = None, bank_dir: Optional[str] = None, splits: Optional[List[str]] = None,
                 expected_bank_hash: Optional[str] = "config", allow_missing_reference: bool = False,
                 allow_missing_diagnostics: bool = False, diag_particles: Optional[int] = None,
                 official_path: Optional[str] = None, limit: Optional[int] = None, check_reference: bool = True) -> dict:
    qc = QC()
    bank_dir = bank_dir or resolve(cfg["bank"])
    bank = bank_info(bank_dir)
    exp = cfg.get("expected_bank_manifest_sha256") if expected_bank_hash == "config" else expected_bank_hash
    if exp:
        qc.check("bank manifest hash == expected", bank["bank_manifest_hash"] == exp, bank["bank_manifest_hash"])
    off = official_manifest_info(official_path or resolve(cfg["official_manifest"]))
    qc.check("official manifest integrity", True, {"file_sha256": off["official_manifest_file_sha256"], "rows": off["official_num_rows"]})
    prompts = load_prompts()
    qc.check("prompt template hash == expected", prompts["template_sha256"] == cfg["expected_prompt_template_sha256"], prompts["template_sha256"])
    files, theta_by_split = {}, {}
    for split in (splits or cfg["splits"]):
        recs = validate_split(cfg, split, qc, bank, bank_dir, off, prompts, files, traces_dir, allow_missing_reference,
                              allow_missing_diagnostics, diag_particles, limit, check_reference)
        theta_by_split[split] = {theta_key(r["theta_star"]) for r in recs}
    ks = sorted(theta_by_split)
    for a in ks:
        for b in ks:
            if a < b:
                cross = theta_by_split[a] & theta_by_split[b]
                qc.check(f"split integrity: no theta_star crosses {a} <-> {b}", not cross, {"crossing": len(cross)})
    return {"status": "PASS" if qc.ok else "FAIL", "n_checks": len(qc.checks), "n_failed": len(qc.failures),
            "failures": qc.failures, "bank": bank, "teacher_model": cfg["teacher_model"], "teacher_revision": cfg["teacher_revision"],
            "official_manifest": {k: v for k, v in off.items() if not k.endswith("_set")}, "files": files, "checks": qc.checks}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--traces-dir", default=None, dest="traces_dir", help="default: config traces_dir")
    ap.add_argument("--bank", default=None, help="default: config bank")
    ap.add_argument("--splits", default=None, help="comma list; default: config splits")
    ap.add_argument("--allow-missing-reference", action="store_true", dest="allow_missing_reference")
    ap.add_argument("--allow-missing-diagnostics", action="store_true", dest="allow_missing_diagnostics")
    ap.add_argument("--no-bank-hash-check", action="store_true", dest="no_bank_hash")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    res = validate_all(cfg, traces_dir=args.traces_dir, bank_dir=args.bank, splits=args.splits.split(",") if args.splits else None,
                       expected_bank_hash=None if args.no_bank_hash else "config", allow_missing_reference=args.allow_missing_reference,
                       allow_missing_diagnostics=args.allow_missing_diagnostics, limit=args.limit)
    out = args.out or os.path.join(args.traces_dir or reports_dir(cfg), "reports" if args.traces_dir else "", "master_trace_70b_qc.json")
    write_json(out, res)
    print(f"70B Master Trace QC: {res['status']} ({res['n_checks']} checks, {res['n_failed']} failed) -> {out}")
    for f in res["failures"]:
        print("  FAIL", f)
    return 0 if res["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
