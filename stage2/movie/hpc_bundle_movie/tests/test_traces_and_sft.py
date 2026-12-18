import json
import os

from compile_sft_dataset import compile_record
from master_trace_schema import (BUDGET, REQUIRED_FIELDS, TEACHERS, bank_info, load_raw_bank_split, read_jsonl,
                                 trace_path, write_jsonl_atomic)
from movie_task import PUBLIC_FIELDS, theta_key
from report_master_traces import build_report
from sft_format import (build_messages, config_message, load_prompts, parse_question, parse_recommendation,
                        visible_text, expected_message_count)
from validate_master_traces import validate_all as validate_traces
from validate_sft_dataset import validate_all as validate_sft

from conftest import SMALL_N


def test_trace_schema_and_qc(small_traces, small_bank):
    for split, n in SMALL_N.items():
        for t in TEACHERS:
            recs = read_jsonl(trace_path(small_traces, split, t))
            assert len(recs) == n and all(all(k in r for k in REQUIRED_FIELDS) for r in recs)
            assert all(len(r["interactions"]) == BUDGET and "diagnostics" in r for r in recs)
    res = validate_traces(small_traces, small_bank, ["train", "val"], TEACHERS, None)
    assert res["status"] == "PASS", res["failures"]
    rep = build_report(small_traces, small_bank, ["train", "val"], TEACHERS, None)
    assert set(rep["by_split"]["train"]) == set(TEACHERS)


def test_trace_qc_catches_corruption(small_traces, small_bank, tmp_path):
    d = str(tmp_path / "bad")
    for split in SMALL_N:
        for t in TEACHERS:
            recs = read_jsonl(trace_path(small_traces, split, t))
            if split == "train" and t == "elbo_eig":
                recs[0]["interactions"][0][2] = "No" if recs[0]["interactions"][0][2] == "Yes" else "Yes"
            write_jsonl_atomic(trace_path(d, split, t), recs)
    res = validate_traces(d, small_bank, ["train", "val"], TEACHERS, None)
    assert res["status"] == "FAIL" and any("D1 rule" in f for f in res["failures"])


def test_sft_compile_validate(small_sft, small_traces, small_bank):
    res = validate_sft(small_sft, small_traces, small_bank, TEACHERS, ["train", "val"])
    assert res["status"] == "PASS", res["failures"]
    rows = read_jsonl(os.path.join(small_sft, "elbo_eig", "train.jsonl"))
    tr = read_jsonl(trace_path(small_traces, "train", "elbo_eig"))
    assert len(rows[0]["messages"]) == expected_message_count()
    seen = tr[0]["seen_movies_names"]
    a, b = parse_question(rows[0]["messages"][2]["content"], seen)
    assert (a, b) == (seen[tr[0]["interactions"][0][0]], seen[tr[0]["interactions"][0][1]])
    assert parse_recommendation(rows[0]["messages"][-1]["content"]) == tr[0]["teacher_recommendation_title"]


def test_sft_hidden_leakage_and_fidelity_detected(small_sft, small_traces, small_bank, tmp_path):
    prompts = load_prompts()
    tr = read_jsonl(trace_path(small_traces, "train", "elbo_eig"))
    leaked = compile_record(tr[0], prompts)
    leaked["messages"][1]["content"] += "\nhint: " + ", ".join(f"{v:.1f}" for v in tr[0]["theta_star"])
    swapped = compile_record(tr[1], prompts)
    swapped["messages"][3]["content"] = "No" if swapped["messages"][3]["content"] == "Yes" else "Yes"
    d = str(tmp_path / "sft_bad")
    for t in TEACHERS:
        for split in SMALL_N:
            rows = read_jsonl(os.path.join(small_sft, t, f"{split}.jsonl"))
            if t == "elbo_eig" and split == "train":
                rows[0], rows[1] = leaked, swapped
            os.makedirs(os.path.join(d, t), exist_ok=True)
            write_jsonl_atomic(os.path.join(d, t, f"{split}.jsonl"), rows)
    res = validate_sft(d, small_traces, small_bank, TEACHERS, ["train", "val"])
    assert res["status"] == "FAIL"
    assert any("theta_star visible" in f or "configuration message" in f for f in res["failures"])
    assert any("answers != trace" in f or "D1 rule" in f for f in res["failures"])


def test_visible_text_has_no_private_fields(small_traces):
    tr = read_jsonl(trace_path(small_traces, "train", "particle_bayes_eig"))[0]
    prompts = load_prompts()
    msgs = build_messages(prompts, {k: tr[k] for k in PUBLIC_FIELDS}, tr["interactions"], tr["teacher_recommendation_idx"])
    vis = visible_text(msgs)
    assert theta_key(tr["theta_star"]).replace(",", ", ") not in vis
    for w in ("posterior", "EIG", "regret", "theta", "utility"):
        assert w not in vis
    assert config_message({k: tr[k] for k in PUBLIC_FIELDS}) == msgs[1]["content"]


def test_prompt_template_pinned_and_over_title():
    p = load_prompts()
    assert len(p["template_sha256"]) == 64 and "Would you prefer watching A over B?" in p["instruction"]
    seen = ["Beneath the Storm over Water", "The Quiet Harbor"]
    q = f"<question>Would you prefer watching {seen[0]} over {seen[1]}?</question>"
    assert parse_question(q, seen) == (seen[0], seen[1])
