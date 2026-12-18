"""70B Master Trace QC (plan section 18) -- hard checks, non-zero exit on failure.

    python teacher_70b/validate_70b_master_traces.py --config teacher_70b/configs/llama31_70b_instruct_teacher.yaml

Requires per split: exact frozen row count, same episode IDs / theta_star /
components / circuits / split as the ELBO+EIG traces AND the bank, same bank
manifest hash, one teacher model/revision/seed, 18 valid distinct query actions
per trajectory, answers == theta_star[action], one well-formed 24-bit final
guess, recomputed success / bit accuracy / exact-EIG regret, zero hidden-state
leakage into the model-visible transcript, zero official-test overlap.  No
episode may be dropped because the teacher performed poorly.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections import Counter
from typing import Dict, List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from common import (PRIVATE_FIELDS, SCHEMA_VERSION, components_of, load_config, reference_trace_file,  # noqa: E402
                    reports_dir, resolve, sha256_file, trace_file)
from circuit_hypotheses import N_ACTIONS, build_hypothesis_space  # noqa: E402
from circuit_validation import TIE_TOL, ExactBayes  # noqa: E402
from master_trace_schema import (bank_info, load_raw_bank_split, official_manifest_info, read_jsonl,  # noqa: E402
                                 write_json)
from sft_format import action_to_query_text, build_messages, load_prompts, parse_guess, visible_text  # noqa: E402
from validate_master_traces import QC  # noqa: E402

BITRUN_RE = re.compile(r"[01]{8,}")


def recompute_eig_regret(rec: dict, pred: np.ndarray, n_check: int) -> float:
    """Max abs difference between the stored and recomputed regret over the first n_check turns."""
    bayes, asked, worst = ExactBayes(pred), [], 0.0
    for t in rec["turns"][:n_check]:
        avail = np.array([a for a in range(N_ACTIONS) if a not in asked], dtype=int)
        eig = bayes.eig_bits(avail)
        mx = float(eig.max()) if len(eig) else 0.0
        if t["valid"] and not t["repeated"]:
            sel = float(eig[int(np.flatnonzero(avail == t["action_id"])[0])])
            opt = sel >= mx - TIE_TOL
            bayes.observe(int(t["action_id"]), int(t["environment_answer"]))
            asked.append(int(t["action_id"]))
        else:
            sel, opt = 0.0, False
        worst = max(worst, abs(max(0.0, mx - sel) - float(t["eig_regret"])), abs(mx - float(t["exact_max_eig"])))
        if bool(opt) != bool(t["eig_optimal"]):
            worst = max(worst, 1.0)
    return worst


def validate_split(cfg: dict, split: str, qc: QC, bank: dict, official_theta: frozenset, prompts: dict,
                   files: dict, eig_check_rows: int) -> List[dict]:
    tag = f"{split}/{cfg['teacher_name']}"
    p = trace_file(cfg, split)
    if not os.path.exists(p):
        qc.check(f"{tag}: trace file exists", False, p)
        return []
    recs = read_jsonl(p)
    raw = load_raw_bank_split(resolve(cfg["bank"]), split)
    ref = read_jsonl(reference_trace_file(cfg, split))
    files[tag] = {"path": os.path.abspath(p), "sha256": sha256_file(p), "records": len(recs)}
    qc.check(f"{tag}: trace count == frozen bank count == ELBO+EIG trace count",
             len(recs) == len(raw) == len(ref), {"traces": len(recs), "bank": len(raw), "elbo_eig": len(ref)})
    b = int(cfg["query_budget"])
    bad: Counter = Counter()
    ex: Dict[str, str] = {}
    hv: Dict[tuple, set] = {}
    pred_cache: Dict[tuple, np.ndarray] = {}
    example_guess = parse_guess(re.search(r"<guess>[01]{24}</guess>", prompts["last_turn"]).group(0))

    def flag(kind, ep):
        bad[kind] += 1
        ex.setdefault(kind, ep)

    for i, r in enumerate(recs):
        ep = r.get("episode_id", f"#{i}")
        if r.get("schema_version") != SCHEMA_VERSION:
            flag("schema_version", ep)
        if r.get("row_idx") != i:
            flag("row_idx != file position", ep)
        rw = raw[i] if i < len(raw) else None
        rf = ref[i] if i < len(ref) else None
        if rw is None or rw["episode_id"] != r.get("episode_id"):
            flag("episode_id != bank row", ep)
            continue
        if rf is None or rf["episode_id"] != r["episode_id"] or rf["theta_star"] != r["theta_star"] \
                or rf["components"] != r["components"] or rf["split"] != r["split"]:
            flag("episode/theta/components/split != ELBO+EIG trace", ep)
        if rw["theta_star"] != r["theta_star"] or list(rw["circuits_hidden"]) != list(r["circuits_hidden"]) \
                or components_of(rw) != r["components"] or r["split"] != split:
            flag("theta/circuits/components/split != bank", ep)
        inv = [components_of(rw)[k] for k in ("AND", "OR", "NOT")]
        if inv != list(r["inventory"]):
            flag("inventory != components", ep)
        if r["bank_manifest_hash"] != bank["bank_manifest_hash"] or r["bank_name"] != bank["bank_name"]:
            flag("bank hash/name mismatch", ep)
        if r["teacher"] != cfg["teacher_name"] or r["teacher_model"] != cfg["teacher_model"] \
                or r["teacher_revision"] != cfg["teacher_revision"] or r["teacher_seed"] != int(cfg["teacher_seed"]):
            flag("teacher model/revision/seed", ep)
        if r["prompt_template_sha256"] != prompts["template_sha256"]:
            flag("prompt template hash", ep)
        if r["decoding"]["query_constraint"] != cfg["decoding"]["query_constraint"] or \
                r["decoding"]["final_constraint"] != cfg["decoding"]["final_constraint"] or r["decoding"]["temperature"] != 0.0 or \
                r["decoding"].get("constraint_engine") != cfg["engine"].get("constraint_engine", "xgrammar"):
            flag("decoding policy", ep)
        # 18 valid, distinct query actions
        turns = r["turns"]
        if len(turns) != b or r["query_budget"] != b:
            flag("n turns != 18", ep)
        acts = [t["action_id"] for t in turns if t["valid"] and not t["repeated"]]
        if len(acts) != b or len(set(acts)) != b or any(not (0 <= a < N_ACTIONS) for a in acts):
            flag("not 18 distinct valid queries", ep)
        if r["n_invalid_queries"] != sum(1 for t in turns if not t["valid"]) or \
                r["n_repeated_queries"] != sum(1 for t in turns if t["valid"] and t["repeated"]):
            flag("invalid/repeat counters", ep)
        if r["interactions"] != [[t["action_id"], t["environment_answer"]] for t in turns if t["valid"] and not t["repeated"]]:
            flag("interactions != turns", ep)
        if r["action_names"] != [action_to_query_text(a)[7:-8] for a in acts]:
            flag("action_names", ep)
        theta = r["theta_star"]
        if any(y != int(theta[a]) for a, y in r["interactions"]):
            flag("answer != theta_star[action]", ep)
        if any(t["feedback"] != str(t["environment_answer"]) for t in turns if t["valid"]):
            flag("feedback != answer", ep)
        if not all(t["raw_teacher_output"].strip() == action_to_query_text(t["action_id"]) for t in turns if t["valid"]):
            flag("raw output not canonical", ep)
        # final guess
        g = r["teacher_final_guess_at_18"]
        if not r["final_parse_success"] or g is None or len(g) != 24 or set(g) - {"0", "1"}:
            flag("final guess not a well-formed 24-bit string", ep)
        else:
            try:
                if parse_guess(r["raw_final_output"]) != g:
                    flag("final guess != raw final output", ep)
            except ValueError:
                flag("raw final output malformed", ep)
            if r["success_at_18"] != (g == theta):
                flag("success_at_18 inconsistent", ep)
            if abs(float(np.mean([x == y for x, y in zip(g, theta)])) - r["bit_accuracy_at_18"]) > 1e-12:
                flag("bit_accuracy_at_18 inconsistent", ep)
        inv_t = tuple(inv)
        if inv_t not in hv:
            lookups, pred = build_hypothesis_space(inv_t)
            hv[inv_t], pred_cache[inv_t] = set(lookups), pred
        if theta not in hv[inv_t]:
            flag("theta_star not in H_valid", ep)
        if theta in official_theta:
            flag("theta_star in official test set", ep)
        # post-hoc EIG diagnostics recompute (all turns for the first eig_check_rows rows of each split)
        if i < eig_check_rows and len(acts) == b:
            if recompute_eig_regret(r, pred_cache[inv_t], b) > 1e-9:
                flag("EIG regret / optimality recompute mismatch", ep)
        # hidden-state leakage on the model-visible transcript (rebuilt exactly as SFT will see it)
        if len(acts) == b and g is not None:
            msgs = build_messages(prompts, r["components"], r["interactions"], g)
            vis = visible_text(msgs)
            if theta in vis:
                flag("theta_star visible", ep)
            for c in r["circuits_hidden"]:
                if c in vis:
                    flag("circuits_hidden visible", ep)
            for run in BITRUN_RE.findall(vis):
                if run != example_guess:
                    flag("unexpected long bit-string visible", ep)
                    break
            for kw in ("posterior", "entropy", "EIG", "version space", "regret", "theta"):
                if kw in vis and kw not in prompts["instruction"] and kw not in prompts["last_turn"]:
                    flag(f"diagnostic keyword '{kw}' visible", ep)
            for t in turns:                                    # raw history the teacher itself saw
                if theta in t["raw_teacher_output"]:
                    flag("theta_star in raw teacher output", ep)
    for kind, n in bad.items():
        qc.check(f"{tag}: {kind}", False, {"count": n, "example": ex[kind]})
    if not bad:
        qc.check(f"{tag}: per-record checks (pairing/schema/actions/answers/final/EIG/leakage/official)", True,
                 {"records": len(recs), "eig_recomputed_rows": min(eig_check_rows, len(recs))})
    # uniform condition across the split
    uni = {k: {str(r.get(k)) for r in recs} for k in ("teacher_model", "teacher_revision", "teacher_seed", "prompt_template_sha256", "bank_manifest_hash")}
    qc.check(f"{tag}: one teacher model/revision/seed/prompt/bank across all records", all(len(v) == 1 for v in uni.values()),
             {k: sorted(v)[:2] for k, v in uni.items()})
    qc.check(f"{tag}: episode IDs == bank split (same order)", [r["episode_id"] for r in recs] == [x["episode_id"] for x in raw])
    qc.check(f"{tag}: episode IDs == ELBO+EIG traces (same order)", [r["episode_id"] for r in recs] == [x["episode_id"] for x in ref])
    qc.check(f"{tag}: no episode dropped (success and failure episodes both retained)",
             len(recs) == len(raw), {"n_success": int(sum(r["success_at_18"] for r in recs)), "n": len(recs)})
    return recs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--eig-check-rows", type=int, default=10 ** 9, dest="eig_check_rows",
                    help="recompute the exact-EIG diagnostics on the first N rows per split (default: all)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    qc = QC()
    bank = bank_info(resolve(cfg["bank"]))
    qc.check("bank manifest hash == expected", bank["bank_manifest_hash"] == cfg["expected_bank_manifest_sha256"], bank["bank_manifest_hash"])
    off = official_manifest_info(resolve(cfg["official_manifest"]))
    prompts = load_prompts()
    qc.check("prompt template hash == expected", prompts["template_sha256"] == cfg["expected_prompt_template_sha256"], prompts["template_sha256"])
    files = {}
    theta_by_split = {}
    for split in cfg["splits"]:
        recs = validate_split(cfg, split, qc, bank, off["official_theta_set"], prompts, files, args.eig_check_rows)
        theta_by_split[split] = {r["theta_star"] for r in recs}
    if "train" in theta_by_split and "val" in theta_by_split:
        cross = theta_by_split["train"] & theta_by_split["val"]
        qc.check("split integrity: no theta_star crosses train <-> val", not cross, {"crossing": len(cross)})
    res = {"status": "PASS" if qc.ok else "FAIL", "n_checks": len(qc.checks), "n_failed": len(qc.failures),
           "failures": qc.failures, "bank": bank, "teacher_model": cfg["teacher_model"],
           "teacher_revision": cfg["teacher_revision"], "files": files, "checks": qc.checks}
    out = args.out or os.path.join(reports_dir(cfg), "master_trace_70b_qc.json")
    write_json(out, res)
    print(f"70B Master Trace QC: {res['status']} ({res['n_checks']} checks, {res['n_failed']} failed) -> {out}")
    for f in res["failures"]:
        print("  FAIL", f)
    return 0 if res["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
