"""Plan 32.5 / 32.6 / 33 / 36 / 40: SFT == trace, split == bank, frozen manifest complete."""
import hashlib
import os

from master_trace_schema import TEACHERS, load_raw_bank_split, read_jsonl, trace_path
from sft_format import parse_answer, parse_guess, parse_query
from tests.conftest import SMALL_N


def test_sft_trace_fidelity(small_sft, small_traces):
    for t in TEACHERS:
        for s in SMALL_N:
            rows = read_jsonl(os.path.join(small_sft, t, f"{s}.jsonl"))
            traces = read_jsonl(trace_path(small_traces, s, t))
            assert len(rows) == len(traces)
            for r, tr in zip(rows, traces):
                msgs = r["messages"]
                got = [[parse_query(msgs[2 + 2 * k]["content"]), parse_answer(msgs[3 + 2 * k]["content"])]
                       for k in range(18)]
                assert got == tr["interactions"][:18]
                assert parse_guess(msgs[-1]["content"]) == tr["teacher_final_guess_at_18"]
                assert r["bank_manifest_hash"] == tr["bank_manifest_hash"]


def test_sft_split_fidelity(small_sft, small_bank):
    for t in TEACHERS:
        for s in SMALL_N:
            bank = load_raw_bank_split(small_bank, s)
            rows = read_jsonl(os.path.join(small_sft, t, f"{s}.jsonl"))
            assert [r["episode_id"] for r in rows] == [b["episode_id"] for b in bank]


def test_sft_validator_passes_and_cross_teacher_checks(small_sft, small_traces, small_bank):
    from validate_sft_dataset import validate_all
    res = validate_all(small_sft, small_traces, small_bank, TEACHERS, list(SMALL_N))
    assert res["status"] == "PASS", res["failures"]
    assert any(k.startswith("cross-teacher") for k in res["checks"])


def test_sft_validator_detects_leak_and_future_turn(small_sft, small_traces, small_bank, tmp_path):
    import json
    import shutil
    from validate_sft_dataset import validate_all
    d = tmp_path / "sft_bad"
    shutil.copytree(small_sft, d)
    p = d / "elbo_eig" / "train.jsonl"
    rows = [json.loads(l) for l in open(p)]
    traces = read_jsonl(trace_path(small_traces, "train", "elbo_eig"))
    rows[0]["messages"][1]["content"] += "\nhint: " + traces[0]["theta_star"]      # theta leak
    rows[1]["messages"][-1]["content"] = f"<guess>{traces[1]['map_table_by_turn'][24]}</guess>" \
        if traces[1]["map_table_by_turn"][24] != traces[1]["map_table_by_turn"][18] else rows[1]["messages"][-1]["content"]
    a19 = traces[2]["interactions"][18][0]
    from sft_format import action_to_query_text
    rows[2]["messages"][1]["content"] += "\n" + action_to_query_text(a19)          # turn-19 info
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    res = validate_all(str(d), small_traces, small_bank, TEACHERS, list(SMALL_N))
    assert res["status"] == "FAIL"
    assert any("theta_star visible" in x for x in res["failures"])
    assert any("19-24" in x for x in res["failures"])


def test_frozen_manifest_hashes_all_outputs(small_sft, small_traces, small_bank, tmp_path):
    from freeze_pre_job_d import main as freeze_main
    from freeze_pre_job_d import all_entries
    import json
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    frozen = tmp_path / "frozen"
    official = os.path.join(root, "data", "circuit_decoding", "official_test_manifest.json")
    args = ["--root", root, "--bank", small_bank, "--official", official, "--traces-dir", small_traces,
            "--sft-dir", small_sft, "--frozen-dir", str(frozen), "--version", "v1"]
    assert freeze_main(args) == 0
    assert freeze_main(args) == 3                       # refuses to overwrite v1
    m = json.load(open(frozen / "circuit_pre_job_d_v1_manifest.json"))
    hashed = {e["path"] for e in all_entries(m)}
    for t in TEACHERS:
        for s in SMALL_N:
            for p in (os.path.join(small_traces, s, f"{t}.jsonl"), os.path.join(small_sft, t, f"{s}.jsonl")):
                assert os.path.relpath(p, root) in hashed
    for e in all_entries(m):
        full = os.path.join(root, e["path"])
        assert hashlib.sha256(open(full, "rb").read()).hexdigest() == e["sha256"]
    lines = open(frozen / "circuit_pre_job_d_v1_sha256.txt").read().splitlines()
    assert len(lines) == len(hashed)
