#!/usr/bin/env python
"""Exact-Bayes+EIG teacher with DETERMINISTIC tie-breaking (rebuttal 2026-11-13, Review 2 Q1) -- without editing frozen files.

The frozen teacher (circuit_validation.run_episode, model "oracle") picks uniformly at random, with the episode's seeded
policy RNG, among the unasked queries whose exact EIG is within TIE_TOL = 1e-9 bits of the maximum (argmax_ties).  This module
adds ONE alternative rule: among those tied queries take the LOWEST canonical query index (A(000)..A(111), B(000)..B(111),
C(000)..C(111)).  Everything else is the frozen code path: exact hard-filtering posterior, exact EIG, MAP read-out (whose own
tie-break uses rng_map and an explicit ``tol`` argument, left untouched), 18-query budget, master-trace schema, SFT compiler.

Registered as a new teacher name ``exact_bayes_eig_lowidx`` (Stage-1 model "oracle").  The default behaviour of every frozen
module is unchanged: the patch is installed only by this wrapper, in the process that rolls out / validates / compiles the new
teacher.  circuit_validation.py, generate_master_traces.py, compile_sft_dataset.py, ... keep their frozen hashes.

    python teacher_tiebreak.py generate        --split train --out data/circuit_decoding/master_traces_tiebreak/train/exact_bayes_eig_lowidx.jsonl [--workers N ...]
    python teacher_tiebreak.py validate-traces --traces-dir ... --splits train,val --out ...
    python teacher_tiebreak.py compile         --traces-dir ... --out-dir ...
    python teacher_tiebreak.py validate-sft    --sft-dir ... --traces-dir ... --out ...
    python teacher_tiebreak.py report          --traces-dir ... --splits train,val --no-ordering-gate
    python teacher_tiebreak.py selftest        (3 training episodes into a temp dir; checks the rule by exact replay)
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import circuit_validation as cv  # noqa: E402  (frozen; patched in place below)
import master_trace_schema as mts  # noqa: E402

NEW_TEACHER = "exact_bayes_eig_lowidx"
_ORIG_ARGMAX_TIES = cv.argmax_ties
_STATE = {"installed": False, "calls": 0, "tie_sizes": []}


def argmax_ties_lowest_index(scores: np.ndarray, rng, tol: float = cv.TIE_TOL, _tol_given: bool = False) -> int:
    """Policy calls (no explicit tol) -> lowest index among entries within TIE_TOL of the max.  The MAP tie-break in
    compute_snapshot passes tol explicitly and keeps the frozen random rule."""
    cand = np.flatnonzero(scores >= scores.max() - tol)
    _STATE["calls"] += 1
    _STATE["tie_sizes"].append(int(len(cand)))
    return int(cand[0])


def _dispatch(scores, rng, tol=None):
    if tol is None:                      # policy call: run_episode never passes tol
        return argmax_ties_lowest_index(scores, rng)
    return _ORIG_ARGMAX_TIES(scores, rng, tol=tol)   # MAP tie-break: frozen behaviour


def register() -> None:
    """Add the new teacher name to the frozen registry objects (mutated in place so every importer sees it)."""
    if NEW_TEACHER not in mts.TEACHER_MODEL_MAP:
        mts.TEACHER_MODEL_MAP[NEW_TEACHER] = "oracle"
        mts.TEACHERS.append(NEW_TEACHER)
        mts.TEACHER_DISPLAY[NEW_TEACHER] = "Exact Bayes+EIG (lowest-index tie-break)"


def install() -> None:
    register()
    if not _STATE["installed"]:
        cv.argmax_ties = _dispatch
        _STATE["installed"] = True


def run_frozen(module: str, argv) -> int:
    install()
    import importlib
    m = importlib.import_module(module)
    if module == "validate_master_traces":
        # the frozen validator keys its exact-teacher self-consistency checks (agreement 1.0, zero regret, zero leaked mass,
        # no ELBO values) on the literal name "exact_bayes_eig"; run them for the new teacher by presenting the records under
        # that name (file paths and the registry still use the new name)
        orig = m.validate_records

        def validate_records_alias(recs, split, teacher, *a, **k):
            if teacher == NEW_TEACHER:
                recs = [dict(r, teacher="exact_bayes_eig") for r in recs]
                teacher = "exact_bayes_eig"
            return orig(recs, split, teacher, *a, **k)
        m.validate_records = validate_records_alias
    return int(m.main(argv) or 0)


def lowest_tied_action(shadow: "cv.ExactBayes", available) -> tuple:
    avail = np.array(sorted(available))
    eig = shadow.eig_bits(avail)
    tied = avail[eig >= eig.max() - cv.TIE_TOL]
    return int(tied.min()), int(len(tied))


def replay_check(trace: dict) -> dict:
    """Replay a trace with the exact posterior: every chosen query must be the lowest-index EIG-optimal one (new rule)."""
    lookups, pred = cv.build_hypothesis_space(tuple(trace["inventory"]))
    shadow = cv.ExactBayes(pred)
    available = list(range(cv.N_ACTIONS))
    ok = True; sizes = []
    for a, y in trace["interactions"][:mts.BENCHMARK_QUERY_BUDGET]:
        low, n = lowest_tied_action(shadow, available)
        sizes.append(n)
        ok &= (int(a) == low)
        shadow.observe(int(a), int(y)); available.remove(int(a))
    return {"rule_respected": bool(ok), "tie_sizes": sizes}


def selftest() -> int:
    import json, tempfile
    tmp = tempfile.mkdtemp(prefix="tiebreak_selftest_")
    out = os.path.join(tmp, "train", f"{NEW_TEACHER}.jsonl")
    bank = os.path.join(HERE, "data", "circuit_decoding", "episode_bank_main")
    rc = run_frozen("generate_master_traces", ["--bank", bank, "--split", "train", "--teacher", NEW_TEACHER, "--replicate", "0",
                                                "--workers", "1", "--limit", "3", "--chunk-size", "3", "--out", out])
    assert rc == 0, "generation failed"
    recs = [json.loads(l) for l in open(out)]
    old = {}
    with open(os.path.join(HERE, "data/circuit_decoding/master_traces/train/exact_bayes_eig.jsonl")) as f:
        for i, l in enumerate(f):
            if i >= 3: break
            r = json.loads(l); old[r["row_idx"]] = r
    for r in recs:
        chk = replay_check(r)
        o = old[r["row_idx"]]
        same = sum(a == b for (a, _), (b, _) in zip(r["interactions"][:18], o["interactions"][:18]))
        print(f"row {r['row_idx']}: rule_respected={chk['rule_respected']} tie sizes={chk['tie_sizes']} | success@18 new={r['success_at_18']} old={o['success_at_18']} "
              f"| agreement new={min(r['oracle_agreement_by_query'][:18])} | queries equal to old trace: {same}/18 | stage1_model={r['stage1_model_name']}")
        assert chk["rule_respected"], "chosen query is not the lowest-index EIG-optimal query"
        assert min(r["oracle_agreement_by_query"][:18]) == 1.0 and max(abs(v) for v in r["exact_eig_regret_bits_by_query"][:18]) <= 1e-9
        assert r["elbo_by_query"] == [] and r["stage1_model_name"] == "oracle"
    # the frozen trace validator on the 3 rows (exact-teacher checks run through the alias)
    rc = run_frozen("validate_master_traces", ["--teachers", NEW_TEACHER, "--traces-dir", tmp, "--bank", bank, "--splits", "train", "--limit", "3", "--out", os.path.join(tmp, "qc.json")])
    qc = json.load(open(os.path.join(tmp, "qc.json")))
    print("trace QC:", {k: qc[k] for k in qc if k in ("status", "passed", "failed", "n_checks")} or list(qc)[:6])
    assert rc == 0, "trace validation failed"
    # default behaviour untouched: the frozen function object is still what other processes import
    assert _ORIG_ARGMAX_TIES.__name__ == "argmax_ties"
    print("SELFTEST OK ->", tmp)
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(__doc__); return 2
    cmd, rest = argv[0], argv[1:]
    if cmd == "selftest":
        return selftest()
    mod = {"generate": "generate_master_traces", "validate-traces": "validate_master_traces", "compile": "compile_sft_dataset",
           "validate-sft": "validate_sft_dataset", "report": "report_master_traces"}[cmd]
    if cmd == "generate" and "--teacher" not in rest:
        rest = ["--teacher", NEW_TEACHER] + rest
    if cmd in ("validate-traces", "compile", "validate-sft", "report") and "--teachers" not in rest:
        rest = ["--teachers", NEW_TEACHER] + rest
    return run_frozen(mod, rest)


if __name__ == "__main__":
    sys.exit(main())
