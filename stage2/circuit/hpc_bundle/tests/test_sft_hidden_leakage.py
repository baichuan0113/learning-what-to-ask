"""Plan 31 / 32.4 / 40: hidden state never appears in model-visible text."""
import json
import os
import re

from master_trace_schema import TEACHERS, load_raw_bank_split, read_jsonl
from sft_format import visible_text
from tests.conftest import SMALL_N


def _pairs(small_sft, small_bank):
    for t in TEACHERS:
        for s in SMALL_N:
            rows = read_jsonl(os.path.join(small_sft, t, f"{s}.jsonl"))
            raw = load_raw_bank_split(small_bank, s)
            for r, b in zip(rows, raw):
                assert r["episode_id"] == b["episode_id"]
                yield r, b


def test_sft_does_not_contain_theta_star(small_sft, small_bank):
    for r, b in _pairs(small_sft, small_bank):
        vis = visible_text(r["messages"])
        assert b["theta_star"] not in vis
        assert "theta" not in vis.lower()


def test_sft_does_not_contain_circuits_hidden(small_sft, small_bank):
    for r, b in _pairs(small_sft, small_bank):
        vis = visible_text(r["messages"])
        for c in b["circuits_hidden"]:
            assert c not in vis
        assert "x[" not in vis                      # symbolic circuit syntax never visible
        assert json.dumps(b["gate_allocation_hidden"]) not in vis
        for t8 in b["truth_tables_hidden"].values():
            for run in re.findall(r"[01]{8,}", vis):
                assert run == "0" * 24 or t8 not in run


def test_visible_text_only_whitelisted_content(small_sft, small_bank):
    from sft_format import config_message, load_prompts
    p = load_prompts()
    for r, b in _pairs(small_sft, small_bank):
        msgs = r["messages"]
        assert msgs[0]["content"] == p["instruction"]
        assert msgs[1]["content"] == config_message(b["num_circuits"], b["num_inputs"], b["components"])
        assert msgs[-2]["content"] == p["last_turn"]
        for m in msgs[3:-2:2]:
            assert m["role"] == "user" and m["content"] in ("0", "1")
        for kw in ("posterior", "entropy", "EIG", "version space", "success", "solve"):
            assert kw not in visible_text(msgs)
