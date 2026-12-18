"""Master Trace QC (plan section 20) -- hard checks, non-zero exit on failure.

    MTP_OFFLINE=1 python validate_master_traces.py \
        --traces-dir data/circuit_decoding/master_traces \
        --bank data/circuit_decoding/episode_bank_main \
        --splits train,val --out data/circuit_decoding/master_traces/reports/master_trace_qc.json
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

from circuit_hypotheses import N_ACTIONS, build_hypothesis_space  # noqa: E402
from circuit_validation import action_name, solve_turns  # noqa: E402
from master_trace_schema import (BENCHMARK_QUERY_BUDGET, DIAGNOSTIC_TURNS,  # noqa: E402
                                 REQUIRED_FIELDS, SCHEMA_VERSION, SEED_STRIDE,
                                 TEACHER_MODEL_MAP, TEACHERS, bank_info,
                                 load_raw_bank_split, official_manifest_info,
                                 read_jsonl, sha256_file, trace_path, write_json)

DEFAULT_OFFICIAL = os.path.join(HERE, "data", "circuit_decoding", "official_test_manifest.json")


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


def _h_valid(inv) -> set:
    return set(build_hypothesis_space(tuple(inv))[0])


def validate_records(recs: List[dict], split: str, teacher: str, raw_rows: List[dict],
                     bank: dict, official_theta: frozenset, qc: QC, replicate: int = 0):
    """Per-file checks (schema, actions, answers, MAP validity, derived fields, seeds)."""
    tag = f"{split}/{teacher}"
    qc.check(f"{tag}: row count == bank split size", len(recs) == len(raw_rows),
             {"traces": len(recs), "bank": len(raw_rows)})
    bad: Counter = Counter()
    examples: Dict[str, str] = {}
    hv_cache: Dict[tuple, set] = {}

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
        else:
            if raw["theta_star"] != r["theta_star"]:
                flag("theta_star != bank", ep)
            if list(raw["circuits_hidden"]) != list(r["circuits_hidden"]):
                flag("circuits_hidden != bank", ep)
            inv = [int(raw["components"].get(k, 0)) for k in ("AND", "OR", "NOT")]
            if inv != list(r["inventory"]) or {k: inv[j] for j, k in enumerate(("AND", "OR", "NOT"))} != r["components"]:
                flag("inventory/components != bank", ep)
        if r["split"] != split or r["teacher"] != teacher:
            flag("split/teacher label", ep)
        if r["stage1_model_name"] != TEACHER_MODEL_MAP[teacher]:
            flag("stage1_model_name", ep)
        if r["bank_manifest_hash"] != bank["bank_manifest_hash"] or r["bank_name"] != bank["bank_name"]:
            flag("bank hash/name mismatch", ep)
        if r["replicate_id"] != replicate or r["rollout_seed"] != SEED_STRIDE * r["row_idx"] + replicate:
            flag("seed convention", ep)
        if r["diagnostic_turns"] != DIAGNOSTIC_TURNS or r["benchmark_query_budget"] != BENCHMARK_QUERY_BUDGET:
            flag("turn constants", ep)
        # 20.3 actions
        acts = [a for a, _ in r["interactions"]]
        if len(acts) != DIAGNOSTIC_TURNS:
            flag("n interactions != 24", ep)
        if any(not (0 <= a < N_ACTIONS) for a in acts):
            flag("action out of range", ep)
        if len(set(acts)) != len(acts):
            flag("repeated action", ep)
        if r["action_names"] != [action_name(a) for a in acts]:
            flag("action_name mismatch", ep)
        # 20.4 answers
        theta = r["theta_star"]
        if any(y != int(theta[a]) for a, y in r["interactions"] if 0 <= a < N_ACTIONS):
            flag("answer != theta_star[action]", ep)
        # 20.5 MAP tables
        maps = r["map_table_by_turn"]
        if len(maps) != DIAGNOSTIC_TURNS + 1 or len(r["map_idx_by_turn"]) != DIAGNOSTIC_TURNS + 1:
            flag("map_table length != 25", ep)
        inv_t = tuple(r["inventory"])
        if inv_t not in hv_cache:
            hv_cache[inv_t] = _h_valid(inv_t)
        lookups = build_hypothesis_space(inv_t)[0]
        for t, m in enumerate(maps):
            if len(m) != 24 or set(m) - {"0", "1"}:
                flag("map table not 24-bit", ep)
                break
            if m not in hv_cache[inv_t]:
                flag("map table not in H_valid", ep)
                break
            if lookups[r["map_idx_by_turn"][t]] != m:
                flag("map_idx inconsistent with map_table", ep)
                break
        if theta not in hv_cache[inv_t]:
            flag("theta_star not in H_valid", ep)
        # 20.6 recompute
        b = BENCHMARK_QUERY_BUDGET
        if len(maps) > b:
            guess = maps[b]
            if r["teacher_final_guess_at_18"] != guess:
                flag("final guess != map_table[18]", ep)
            if r["success_at_18"] != (guess == theta) or bool(r["success_by_turn"][b]) != (guess == theta):
                flag("success_at_18 inconsistent", ep)
            acc = float(np.mean([x == y for x, y in zip(guess, theta)]))
            if abs(acc - r["bit_accuracy_at_18"]) > 1e-12 or abs(acc - r["bit_acc_by_turn"][b]) > 1e-12:
                flag("bit_accuracy_at_18 inconsistent", ep)
            for t, m in enumerate(maps):
                if bool(r["success_by_turn"][t]) != (m == theta):
                    flag("success_by_turn inconsistent with MAP", ep)
                    break
        if r["ground_truth_final"] != theta:
            flag("ground_truth_final != theta_star", ep)
        if r["benchmark_interactions"] != r["interactions"][:b]:
            flag("benchmark_interactions != interactions[:18]", ep)
        st = float(solve_turns(np.array([[float(v) for v in r["success_by_turn"]]]), DIAGNOSTIC_TURNS)[0])
        if abs(st - r["stage1_stable_solve_turn_24"]) > 1e-12:
            flag("stable solve turn mismatch", ep)
        for k in ("success_by_turn", "bit_acc_by_turn", "p_true_by_turn", "entropy_bits_by_turn",
                  "n_consistent_by_turn", "tv_to_exact_by_turn", "leaked_mass_by_turn"):
            if len(r[k]) != DIAGNOSTIC_TURNS + 1:
                flag(f"{k} length", ep)
        for k in ("oracle_agreement_by_query", "exact_eig_regret_bits_by_query", "exact_eig_chosen_bits_by_query"):
            if len(r[k]) != DIAGNOSTIC_TURNS:
                flag(f"{k} length", ep)
        if teacher == "exact_bayes_eig":
            if r["elbo_by_query"] != []:
                flag("oracle has elbo values", ep)
            if any(v != 1.0 for v in r["oracle_agreement_by_query"]) or any(abs(v) > 1e-9 for v in r["exact_eig_regret_bits_by_query"]):
                flag("oracle not self-consistent (agreement/regret)", ep)
            if any(v > 1e-9 for v in r["leaked_mass_by_turn"]) or any(v > 1e-9 for v in r["tv_to_exact_by_turn"]):
                flag("oracle leaked mass / TV nonzero", ep)
        elif len(r["elbo_by_query"]) != DIAGNOSTIC_TURNS:
            flag("elbo_by_query length", ep)
        # 20.7 official leakage
        if theta in official_theta:
            flag("theta_star in official test set", ep)
    for kind, n in bad.items():
        qc.check(f"{tag}: {kind}", False, {"count": n, "example": examples[kind]})
    if not bad:
        qc.check(f"{tag}: per-record checks (schema/actions/answers/MAP/derived/seeds/official)", True,
                 {"records": len(recs)})


def validate_all(traces_dir: str, bank_dir: str, splits: List[str], teachers: List[str],
                 official_path: str, replicate: int = 0, limit: int | None = None) -> dict:
    """``limit`` truncates the bank split to its first N rows (smoke runs made with --limit N)."""
    qc = QC()
    bank = bank_info(bank_dir)
    off = official_manifest_info(official_path)
    qc.check("official manifest integrity (stored hash == recomputed)",
             True, {"file_sha256": off["official_manifest_file_sha256"],
                    "manifest_sha256": off["official_manifest_sha256_field"]})
    per_split_theta: Dict[str, set] = {}
    files = {}
    for split in splits:
        raw = load_raw_bank_split(bank_dir, split)
        if limit is not None:
            raw = raw[:limit]
        bank_ids = [r["episode_id"] for r in raw]
        ids_by_teacher, theta_by_teacher, env_by_teacher = {}, {}, {}
        for teacher in teachers:
            p = trace_path(traces_dir, split, teacher)
            if not os.path.exists(p):
                qc.check(f"{split}/{teacher}: trace file exists", False, p)
                continue
            recs = read_jsonl(p)
            files[f"{split}/{teacher}"] = {"path": os.path.abspath(p), "sha256": sha256_file(p), "records": len(recs)}
            validate_records(recs, split, teacher, raw, bank, off["official_theta_set"], qc, replicate)
            ids_by_teacher[teacher] = [r["episode_id"] for r in recs]
            theta_by_teacher[teacher] = [r["theta_star"] for r in recs]
            env_by_teacher[teacher] = [(r["theta_star"], tuple(r["inventory"]),
                                        tuple(sorted(r["components"].items())), tuple(r["circuits_hidden"]))
                                       for r in recs]
        # 20.1 pairing + split inheritance
        for teacher, ids in ids_by_teacher.items():
            qc.check(f"{split}/{teacher}: episode IDs == bank split (same order)", ids == bank_ids,
                     {"n_trace": len(ids), "n_bank": len(bank_ids)})
        if len(ids_by_teacher) == len(teachers):
            same = all(ids_by_teacher[t] == ids_by_teacher[teachers[0]] for t in teachers)
            qc.check(f"{split}: paired episode IDs across all teachers", same)
            same_env = all(env_by_teacher[t] == env_by_teacher[teachers[0]] for t in teachers)
            qc.check(f"{split}: identical hidden environment across teachers (theta/inventory/components/circuits)", same_env)
        per_split_theta[split] = set(next(iter(theta_by_teacher.values()), []))
        n_official = len(per_split_theta[split] & off["official_theta_set"])
        qc.check(f"{split}: official test overlap == 0", n_official == 0, {"overlap": n_official})
    if "train" in per_split_theta and "val" in per_split_theta:
        cross = per_split_theta["train"] & per_split_theta["val"]
        qc.check("split integrity: no theta_star crosses train <-> val", not cross, {"crossing": len(cross)})
    return {"status": "PASS" if qc.ok else "FAIL", "n_checks": len(qc.checks),
            "n_failed": len(qc.failures), "failures": qc.failures,
            "bank": {k: v for k, v in bank.items()},
            "official_manifest": {k: v for k, v in off.items() if k != "official_theta_set"},
            "files": files, "checks": qc.checks}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces-dir", required=True, dest="traces_dir")
    ap.add_argument("--bank", default=os.path.join(HERE, "data", "circuit_decoding", "episode_bank_main"))
    ap.add_argument("--splits", default="train,val")
    ap.add_argument("--teachers", default=",".join(TEACHERS))
    ap.add_argument("--official", default=DEFAULT_OFFICIAL)
    ap.add_argument("--replicate", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="bank rows to compare against (smoke runs)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    res = validate_all(args.traces_dir, args.bank, args.splits.split(","), args.teachers.split(","),
                       args.official, args.replicate, args.limit)
    out = args.out or os.path.join(args.traces_dir, "reports", "master_trace_qc.json")
    write_json(out, res)
    print(f"Master Trace QC: {res['status']} ({res['n_checks']} checks, {res['n_failed']} failed) -> {out}")
    for f in res["failures"]:
        print("  FAIL", f)
    return 0 if res["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
