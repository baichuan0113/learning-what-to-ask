"""Plan 20.1 / 20.2 / 40: all teachers see the same paired environments."""
from master_trace_schema import TEACHERS, read_jsonl, trace_path
from tests.conftest import SMALL_N


def test_same_episode_ids_across_all_three_teachers(small_traces):
    for s in SMALL_N:
        ids = [[r["episode_id"] for r in read_jsonl(trace_path(small_traces, s, t))] for t in TEACHERS]
        assert all(x == ids[0] for x in ids) and len(ids[0]) == SMALL_N[s]


def test_same_theta_across_all_three_teachers(small_traces):
    for s in SMALL_N:
        envs = [[(r["theta_star"], tuple(r["inventory"]), tuple(sorted(r["components"].items())),
                  tuple(r["circuits_hidden"])) for r in read_jsonl(trace_path(small_traces, s, t))]
                for t in TEACHERS]
        assert all(x == envs[0] for x in envs)


def test_validator_passes_on_paired_small_set(small_traces, small_bank):
    from validate_master_traces import validate_all
    res = validate_all(small_traces, small_bank, list(SMALL_N), TEACHERS,
                       official_path=__import__("validate_master_traces").DEFAULT_OFFICIAL)
    assert res["status"] == "PASS", res["failures"]


def test_validator_detects_tampering(small_traces, small_bank, tmp_path):
    import json
    import shutil
    from validate_master_traces import DEFAULT_OFFICIAL, validate_all
    d = tmp_path / "traces_bad"
    shutil.copytree(small_traces, d)
    p = d / "train" / "elbo_random.jsonl"
    recs = [json.loads(l) for l in open(p)]
    recs[0]["interactions"][3][1] ^= 1                      # wrong environment answer
    recs[1]["interactions"][5][0] = recs[1]["interactions"][4][0]   # repeated action
    with open(p, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    res = validate_all(str(d), small_bank, list(SMALL_N), TEACHERS, DEFAULT_OFFICIAL)
    assert res["status"] == "FAIL"
    assert any("answer != theta_star" in x for x in res["failures"])
    assert any("repeated action" in x for x in res["failures"])
