"""Plan 19 / 40: rollout records are well-formed and match the environment."""
import os

from circuit_hypotheses import N_ACTIONS, build_hypothesis_space
from circuit_validation import action_name
from master_trace_schema import (BENCHMARK_QUERY_BUDGET, DIAGNOSTIC_TURNS, REQUIRED_FIELDS,
                                 SCHEMA_VERSION, SEED_STRIDE, TEACHERS, read_jsonl, trace_path)
from tests.conftest import SMALL_N


def _all(small_traces):
    return {(s, t): read_jsonl(trace_path(small_traces, s, t)) for s in SMALL_N for t in TEACHERS}


def test_all_three_teachers_run_and_schema_complete(small_traces):
    for (s, t), recs in _all(small_traces).items():
        assert len(recs) == SMALL_N[s]
        for r in recs:
            assert r["schema_version"] == SCHEMA_VERSION
            assert all(k in r for k in REQUIRED_FIELDS)
            assert r["teacher"] == t and r["split"] == s
            assert r["diagnostic_turns"] == DIAGNOSTIC_TURNS == 24
            assert r["benchmark_query_budget"] == BENCHMARK_QUERY_BUDGET == 18


def test_no_repeated_actions(small_traces):
    for recs in _all(small_traces).values():
        for r in recs:
            acts = [a for a, _ in r["interactions"]]
            assert len(acts) == 24 and len(set(acts)) == 24
            assert all(0 <= a < N_ACTIONS for a in acts)
            assert r["action_names"] == [action_name(a) for a in acts]
            assert r["benchmark_interactions"] == r["interactions"][:18]


def test_all_rollout_answers_match_theta(small_traces):
    for recs in _all(small_traces).values():
        for r in recs:
            for a, y in r["interactions"]:
                assert y == int(r["theta_star"][a])


def test_map_tables_valid_and_final_guess_24_bits(small_traces):
    for recs in _all(small_traces).values():
        for r in recs:
            assert len(r["map_table_by_turn"]) == 25
            hv = set(build_hypothesis_space(tuple(r["inventory"]))[0])
            for m in r["map_table_by_turn"]:
                assert len(m) == 24 and set(m) <= {"0", "1"} and m in hv
            g = r["teacher_final_guess_at_18"]
            assert g == r["map_table_by_turn"][18] and len(g) == 24
            assert r["success_at_18"] == (g == r["theta_star"])


def test_seed_convention(small_traces):
    for recs in _all(small_traces).values():
        for i, r in enumerate(recs):
            assert r["row_idx"] == i and r["replicate_id"] == 0
            assert r["rollout_seed"] == SEED_STRIDE * i
