"""Plan 20.7 / 20.8 / 40: no official truth table, no train<->val crossing."""
from master_trace_schema import TEACHERS, read_jsonl, trace_path
from tests.conftest import SMALL_N


def test_master_trace_official_overlap_zero(small_traces, official_theta):
    n = 0
    for s in SMALL_N:
        for t in TEACHERS:
            for r in read_jsonl(trace_path(small_traces, s, t)):
                n += 1
                assert r["theta_star"] not in official_theta
                assert r["ground_truth_final"] not in official_theta
    assert n == sum(SMALL_N.values()) * len(TEACHERS)


def test_master_trace_split_inherits_bank(small_traces, small_bank):
    from master_trace_schema import load_raw_bank_split
    for s in SMALL_N:
        bank_ids = [r["episode_id"] for r in load_raw_bank_split(small_bank, s)]
        for t in TEACHERS:
            assert [r["episode_id"] for r in read_jsonl(trace_path(small_traces, s, t))] == bank_ids
    tr = {r["theta_star"] for r in read_jsonl(trace_path(small_traces, "train", "elbo_eig"))}
    va = {r["theta_star"] for r in read_jsonl(trace_path(small_traces, "val", "elbo_eig"))}
    assert not (tr & va)
