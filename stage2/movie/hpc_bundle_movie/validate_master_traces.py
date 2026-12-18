"""Master Trace QC (plan section 12.5) -- hard checks, non-zero exit on failure.

    MTP_OFFLINE=1 python validate_master_traces.py --traces-dir data/movie_recommendation/master_traces \
        --bank data/movie_recommendation/episode_bank_main --splits train,val,synthetic_test
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from typing import Dict, List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from master_trace_schema import (BUDGET, DIAG_FIELDS, REQUIRED_FIELDS, SCHEMA_VERSION, SEED_STRIDE,  # noqa: E402
                                 STAGE1_METRICS, TEACHER_MODEL_MAP, TEACHERS, bank_info, load_raw_bank_split,
                                 official_manifest_info, read_jsonl, sha256_file, trace_path, write_json)
from movie_task import (N_SEEN, PUBLIC_FIELDS, answer_for_pair, normalize_title, optimal_unseen,  # noqa: E402
                        score_recommendation, table_hash, theta_key, utilities)


class QC:
    def __init__(self):
        self.checks: Dict[str, dict] = {}
        self.failures: List[str] = []

    def check(self, name: str, ok: bool, detail=None):
        self.checks[name] = {"status": "PASS" if ok else "FAIL", "detail": detail}
        if not ok:
            self.failures.append(f"{name}: {detail}")

    @property
    def ok(self):
        return not self.failures


def validate_records(recs: List[dict], split: str, teacher: str, raw_rows: List[dict], bank: dict, off: dict,
                     qc: QC, replicate: int = 0, user_model: str = "deterministic"):
    tag = f"{split}/{teacher}"
    qc.check(f"{tag}: row count == bank split size", len(recs) == len(raw_rows), {"traces": len(recs), "bank": len(raw_rows)})
    bad: Counter = Counter()
    examples: Dict[str, str] = {}

    def flag(kind, ep):
        bad[kind] += 1
        examples.setdefault(kind, ep)

    for i, r in enumerate(recs):
        ep = r.get("episode_id", f"#{i}")
        missing = [k for k in REQUIRED_FIELDS if k not in r]
        if missing:
            flag(f"missing fields {missing[:3]}", ep)
            continue
        if r["schema_version"] != SCHEMA_VERSION:
            flag("schema_version", ep)
        if r["row_idx"] != i:
            flag("row_idx != file position", ep)
        raw = raw_rows[i] if i < len(raw_rows) else None
        if raw is None or raw["episode_id"] != r["episode_id"]:
            flag("episode_id != bank row", ep)
            continue
        if raw["theta_star"] != r["theta_star"]:
            flag("theta_star != bank", ep)
        if any(raw[k] != r[k] for k in PUBLIC_FIELDS):
            flag("public fields != bank", ep)
        if r["split"] != split or r["teacher"] != teacher or r["stage1_model_name"] != TEACHER_MODEL_MAP[teacher]:
            flag("split/teacher label", ep)
        if r["bank_manifest_hash"] != bank["bank_manifest_hash"] or r["bank_name"] != bank["bank_name"]:
            flag("bank hash/name mismatch", ep)
        if r["replicate_id"] != replicate or r["rollout_seed"] != SEED_STRIDE * r["row_idx"] + replicate:
            flag("seed convention", ep)
        if r["question_budget"] != BUDGET or r["user_model"] != user_model:
            flag("budget / user_model", ep)
        inter = r["interactions"]
        if len(inter) != BUDGET or len(r["pair_utilities"]) != BUDGET or len(r["valid_by_query"]) != BUDGET:
            flag("interaction length != 10", ep)
            continue
        theta = r["theta_star"]
        u_seen = utilities(theta, r["seen_movies_attribute_scores"])
        u_unseen = utilities(theta, r["unseen_movies_attribute_scores"])
        pairs_seen = set()
        for k, (a, b, ans) in enumerate(inter):
            if not (0 <= a < N_SEEN and 0 <= b < N_SEEN and a != b):
                flag("invalid question indices (teacher)", ep)
                break
            if not r["valid_by_query"][k]:
                flag("teacher question flagged invalid", ep)
                break
            pr = (min(a, b), max(a, b))
            if (pr in pairs_seen) != bool(r["repeated_by_query"][k]):
                flag("repeat flag inconsistent", ep)
                break
            pairs_seen.add(pr)
            if user_model == "deterministic" and ans != answer_for_pair(u_seen[a], u_seen[b], r["no_preference_eps"]):
                flag("answer != D1 rule", ep)
                break
            if ans not in ("Yes", "No", "No Preference"):
                flag("answer not in the answer set", ep)
                break
            pu = r["pair_utilities"][k]
            if abs(pu[0] - u_seen[a]) > 1e-9 or abs(pu[1] - u_seen[b]) > 1e-9:
                flag("pair_utilities != recomputed", ep)
                break
        rec_idx = r["teacher_recommendation_idx"]
        if rec_idx is None or not (0 <= rec_idx < len(u_unseen)):
            flag("teacher recommendation index invalid", ep)
            continue
        if normalize_title(r["unseen_movies_names"][rec_idx]) != r["teacher_recommendation_title"]:
            flag("recommendation title != index", ep)
        sc = score_recommendation(u_unseen, rec_idx)
        if sc["success"] != r["success_at_10"] or sc["top1_stage1"] != r["top1_stage1_at_10"] or sc["rank"] != r["rank_at_10"] \
                or abs(sc["norm_rank"] - r["norm_rank_at_10"]) > 1e-12 or abs(sc["norm_regret"] - r["norm_regret_at_10"]) > 1e-9:
            flag("final metrics != recomputed", ep)
        best, umax = optimal_unseen(u_unseen)
        if best != r["best_unseen_idx"] or abs(umax - r["best_unseen_utility"]) > 1e-9:
            flag("best_unseen != recomputed", ep)
        mb = r["metrics_by_turn"]
        if any(len(mb[m]) != BUDGET + 1 for m in STAGE1_METRICS) or len(r["theta_hat_by_turn"]) != BUDGET + 1:
            flag("by-turn metric length != 11", ep)
        # the Stage-1 top1 at the final turn must agree with the recommendation (same argmax) -- except on episodes whose
        # optimum is tied: the Stage-1 metric takes a float32 argmax among the tied movies (arbitrary), while
        # top1_stage1_at_10 / success_at_10 use the exact tie-preserving utilities (movie_task.UTILITY_DECIMALS)
        if len(best) == 1 and bool(mb["top1"][BUDGET]) != r["top1_stage1_at_10"]:
            flag("top1_by_turn[10] != top1_stage1_at_10", ep)
        if "diagnostics" in r:
            d = r["diagnostics"]
            if any(k not in d for k in DIAG_FIELDS):
                flag("diagnostics fields missing", ep)
            elif len(d["ref_p_best_by_turn"]) != BUDGET + 1 or len(d["ref_eig_optimal_by_query"]) != BUDGET:
                flag("diagnostics length", ep)
            elif any(v < -1e-9 for v in d["ref_eig_regret_nats_by_query"]) or any(not (0 <= v <= 1 + 1e-9) for v in d["ref_p_best_by_turn"]):
                flag("diagnostics out of range", ep)
        # official leakage
        if theta_key(theta) in off["official_theta_set"]:
            flag("theta_star in official set", ep)
        if table_hash(r["seen_movies_attribute_scores"], r["unseen_movies_attribute_scores"]) in off["official_table_set"]:
            flag("score table in official set", ep)
        if any(normalize_title(t) in off["official_title_set"] for t in r["seen_movies_names"] + r["unseen_movies_names"]):
            flag("official title used", ep)
        tc = r["teacher_config"]
        if teacher != "particle_bayes_eig" and (tc.get("transform") != "theta = 0.9*sigmoid(z)" or tc.get("theta_max") != 0.9 or tc.get("tau") != 0.1):
            flag("ELBO teacher config != frozen transform (plan 10.1)", ep)
    for kind, n in bad.items():
        qc.check(f"{tag}: {kind}", False, {"count": n, "example": examples[kind]})
    if not bad:
        qc.check(f"{tag}: per-record checks (schema/answers/final/diagnostics/leakage/config)", True, {"records": len(recs)})


def validate_all(traces_dir: str, bank_dir: str, splits: List[str], teachers: List[str], official_path: str | None,
                 replicate: int = 0, limit: int | None = None, user_model: str = "deterministic") -> dict:
    qc = QC()
    bank = bank_info(bank_dir)
    off = official_manifest_info(official_path)
    qc.check("official manifest integrity", True, {"file_sha256": off["official_manifest_file_sha256"],
                                                    "manifest_sha256": off["official_manifest_sha256_field"]})
    files, theta_by_split = {}, {}
    for split in splits:
        raw = load_raw_bank_split(bank_dir, split)
        if limit is not None:
            raw = raw[:limit]
        bank_ids = [r["episode_id"] for r in raw]
        ids_by_teacher, inter_by_teacher = {}, {}
        for teacher in teachers:
            p = trace_path(traces_dir, split, teacher)
            if not os.path.exists(p):
                qc.check(f"{split}/{teacher}: trace file exists", False, p)
                continue
            recs = read_jsonl(p)
            files[f"{split}/{teacher}"] = {"path": os.path.abspath(p), "sha256": sha256_file(p), "records": len(recs)}
            validate_records(recs, split, teacher, raw, bank, off, qc, replicate, user_model)
            ids_by_teacher[teacher] = [r["episode_id"] for r in recs]
            inter_by_teacher[teacher] = [(r["theta_key"] if "theta_key" in r else theta_key(r["theta_star"]),
                                          r["table_hash"] if "table_hash" in r else None) for r in recs]
        for teacher, ids in ids_by_teacher.items():
            qc.check(f"{split}/{teacher}: episode IDs == bank split (same order)", ids == bank_ids,
                     {"n_trace": len(ids), "n_bank": len(bank_ids)})
        if len(ids_by_teacher) == len(teachers):
            qc.check(f"{split}: paired episode IDs across all teachers",
                     all(ids_by_teacher[t] == ids_by_teacher[teachers[0]] for t in teachers))
        theta_by_split[split] = {theta_key(r["theta_star"]) for r in raw}
    for a in splits:
        for b in splits:
            if a < b:
                cross = theta_by_split[a] & theta_by_split[b]
                qc.check(f"split integrity: no theta_star crosses {a} <-> {b}", not cross, {"crossing": len(cross)})
    return {"status": "PASS" if qc.ok else "FAIL", "n_checks": len(qc.checks), "n_failed": len(qc.failures),
            "failures": qc.failures, "bank": bank,
            "official_manifest": {k: v for k, v in off.items() if not k.endswith("_set")},
            "files": files, "checks": qc.checks}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces-dir", required=True, dest="traces_dir")
    ap.add_argument("--bank", default=os.path.join(HERE, "data", "movie_recommendation", "episode_bank_main"))
    ap.add_argument("--splits", default="train,val,synthetic_test")
    ap.add_argument("--teachers", default=",".join(TEACHERS))
    ap.add_argument("--official", default=None)
    ap.add_argument("--replicate", type=int, default=0)
    ap.add_argument("--user-model", default="deterministic", dest="user_model")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    res = validate_all(args.traces_dir, args.bank, args.splits.split(","), args.teachers.split(","), args.official,
                       args.replicate, args.limit, args.user_model)
    out = args.out or os.path.join(args.traces_dir, "reports", "master_trace_qc.json")
    write_json(out, res)
    print(f"Master Trace QC: {res['status']} ({res['n_checks']} checks, {res['n_failed']} failed) -> {out}")
    for f in res["failures"]:
        print("  FAIL", f)
    return 0 if res["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
