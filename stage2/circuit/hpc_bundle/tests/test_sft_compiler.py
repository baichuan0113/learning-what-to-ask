"""Plan 26-30 / 40: SFT compiler output structure."""
import json
import os

from master_trace_schema import TEACHERS, read_jsonl, trace_path
from sft_format import (COMPILER_VERSION, SFT_SCHEMA_VERSION, load_prompts, parse_guess,
                        parse_query)
from tests.conftest import SMALL_N


def test_sft_files_and_stats_exist(small_sft):
    for t in TEACHERS:
        for s in SMALL_N:
            assert os.path.exists(os.path.join(small_sft, t, f"{s}.jsonl"))
        st = json.load(open(os.path.join(small_sft, t, "stats.json")))
        assert st["schema_version"] == SFT_SCHEMA_VERSION and st["compiler_version"] == COMPILER_VERSION
        assert st["splits"]["train"]["rows"] == SMALL_N["train"]
        assert st["splits"]["train"]["query_targets"] == 18 * SMALL_N["train"]


def test_sft_uses_only_first_18_queries(small_sft, small_traces):
    for t in TEACHERS:
        for s in SMALL_N:
            rows = read_jsonl(os.path.join(small_sft, t, f"{s}.jsonl"))
            traces = read_jsonl(trace_path(small_traces, s, t))
            for r, tr in zip(rows, traces):
                msgs = r["messages"]
                assistant = [m for m in msgs if m["role"] == "assistant"]
                queries = [parse_query(m["content"]) for m in assistant[:-1]]
                assert len(queries) == 18 == r["query_budget"]
                assert queries == [a for a, _ in tr["interactions"][:18]]
                assert len(msgs) == 2 + 36 + 2
                assert msgs[0]["role"] == "system" and msgs[1]["role"] == "user"
                assert msgs[-2]["role"] == "user" and msgs[-1]["role"] == "assistant"


def test_sft_final_target_is_map_at_18(small_sft, small_traces):
    for t in TEACHERS:
        for s in SMALL_N:
            rows = read_jsonl(os.path.join(small_sft, t, f"{s}.jsonl"))
            traces = read_jsonl(trace_path(small_traces, s, t))
            for r, tr in zip(rows, traces):
                g = parse_guess(r["messages"][-1]["content"])
                assert g == tr["teacher_final_guess_at_18"] == tr["map_table_by_turn"][18]
                assert r["final_target_source"] == "teacher_map_at_18"
                # the teacher's answer is kept even when wrong (never replaced by theta_star)
                if not tr["success_at_18"]:
                    assert g != tr["theta_star"]


def test_cross_teacher_prompt_hash_identical(small_sft):
    p = load_prompts()
    hashes, systems = set(), set()
    for t in TEACHERS:
        for s in SMALL_N:
            for r in read_jsonl(os.path.join(small_sft, t, f"{s}.jsonl")):
                hashes.add(r["prompt_template_sha256"])
                systems.add(r["messages"][0]["content"])
                assert r["messages"][-2]["content"] == p["last_turn"]
    assert hashes == {p["template_sha256"]} and len(systems) == 1


def test_ground_truth_ablation_is_separately_named(small_traces, tmp_path):
    import pytest
    from compile_sft_dataset import main as compile_main
    with pytest.raises(AssertionError):
        compile_main(["--traces-dir", small_traces, "--out-dir", str(tmp_path / "circuit_sft_v1"),
                      "--final-target", "ground_truth"])
    out = str(tmp_path / "circuit_sft_v1_gtfinal_ablation")
    assert compile_main(["--traces-dir", small_traces, "--out-dir", out, "--final-target", "ground_truth"]) == 0
    for r in read_jsonl(os.path.join(out, "elbo_random", "train.jsonl")):
        assert r["final_target_source"] == "ground_truth_ablation"
