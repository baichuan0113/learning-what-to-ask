"""Unit tests of the v2 belief-scratchpad format, the replay and the compiler (CPU, seconds)."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
if BUNDLE not in sys.path:
    sys.path.insert(0, BUNDLE)

from sft_format import parse_guess, parse_query  # noqa: E402
from sft_format_v2 import (belief_text, build_messages_v2, final_is_consistent, guess_belief_consistency,  # noqa: E402
                           load_prompts_v2, parse_belief, split_scratchpad)


def test_belief_roundtrip():
    m = np.linspace(0, 1, 24)
    t = belief_text(m)
    assert t.startswith("<belief>") and t.endswith("</belief>")
    v = parse_belief(t)
    assert len(v) == 24 and max(abs(a - round(b, 2)) for a, b in zip(v, m)) < 1e-9


def test_parse_belief_rejects():
    with pytest.raises(ValueError):
        parse_belief("<belief>" + ", ".join(["0.50"] * 23) + "</belief>")
    with pytest.raises(ValueError):
        parse_belief("<belief>" + ", ".join(["1.50"] * 24) + "</belief>")
    with pytest.raises(ValueError):
        parse_belief("<query>A(0,0,0)</query>")


def test_split_and_action_parsers():
    b = belief_text([0.5] * 24)
    sp = split_scratchpad(b + "\n<query>B(0,1,1)</query>")
    assert sp["belief"] == b and sp["belief_values"] == [0.5] * 24 and parse_query(sp["action"]) == 8 + 3
    sp = split_scratchpad("<query>B(0,1,1)</query>")          # no belief -> action only
    assert sp["belief"] is None and parse_query(sp["action"]) == 11
    sp = split_scratchpad("<belief>oops</belief>\n<guess>" + "0" * 24 + "</guess>")
    assert sp["belief"] is not None and sp["belief_values"] is None and parse_guess(sp["action"]) == "0" * 24


def test_guess_consistency():
    v = [0.0] * 12 + [1.0] * 12
    assert guess_belief_consistency(v, "0" * 12 + "1" * 12)["consistent"]
    assert not guess_belief_consistency(v, "1" * 24)["consistent"]
    v[0] = 0.5
    r = guess_belief_consistency(v, "1" + "0" * 11 + "1" * 12)
    assert r["consistent"] and r["n_undetermined"] == 1


def test_build_messages_layout():
    prompts = load_prompts_v2()
    interactions = [[a, a % 2] for a in range(18)]
    beliefs = [[0.5] * 24 for _ in range(19)]
    msgs = build_messages_v2(prompts, {"AND": 3, "OR": 3, "NOT": 0}, interactions, beliefs, "01" * 12)
    assert len(msgs) == 40 and msgs[0]["role"] == "system" and msgs[-1]["role"] == "assistant"
    assert all(m["content"].startswith("<belief>") for m in msgs[2:-2:2])
    assert msgs[-1]["content"].endswith("<guess>" + "01" * 12 + "</guess>")
    assert final_is_consistent(msgs[-1]["content"])["n_undetermined"] == 24


def test_replay_matches_recorded_summaries():
    from belief_replay import replay_file
    from master_trace_schema import trace_path
    traces = os.path.join(BUNDLE, "data", "circuit_decoding", "master_traces")
    if not os.path.exists(trace_path(traces, "val", "elbo_eig")):
        pytest.skip("master traces not present")
    for teacher in ("elbo_eig", "exact_bayes_eig"):
        out = replay_file(trace_path(traces, "val", teacher), teacher, workers=1, limit=2)
        assert all(o["checks"]["ok"] for o in out)
        assert all(len(o["marginals"]) == 19 and len(o["marginals"][0]) == 24 for o in out)
