import numpy as np
import pytest


def test_query_parser_roundtrip():
    from sft_format import action_to_query_text, parse_query
    for a in range(24):
        assert parse_query(action_to_query_text(a)) == a
    assert parse_query("<query>B(0,1,1)</query>") == 8 + 3
    assert parse_query("  <query>C(1,0,0)</query>\n") == 16 + 4
    for bad in ["<query>D(0,0,0)</query>", "<query>A(0,0)</query>", "A(0,0,0)", "<query>A(0,0,0)</query> extra",
                "<query>A(2,0,0)</query>", ""]:
        with pytest.raises(ValueError):
            parse_query(bad)


def test_invalid_query_policy():
    from interactive_environment import INVALID_FEEDBACK, CircuitEnvironment, classify_query, environment_step
    env = CircuitEnvironment(np.ones(24, dtype=np.uint8))
    asked = {}
    cls = classify_query("Sure! Let me query <query>A(0,0,0)</query> first.", asked)
    assert cls["valid"] is False and cls["action_id"] is None and cls["lenient_query_found"] is True
    y, fb = environment_step(env, cls, asked)
    assert y is None and fb == INVALID_FEEDBACK == "Invalid query."
    assert asked == {}                              # no hidden bit revealed, no repair
    cls2 = classify_query("I don't know.", asked)
    assert cls2["valid"] is False and cls2["lenient_query_found"] is False


def test_repeated_query_policy():
    from interactive_environment import CircuitEnvironment, classify_query, environment_step
    theta = np.array([int(c) for c in "100000001111011100010011"], dtype=np.uint8)
    env = CircuitEnvironment(theta)
    asked = {}
    c1 = classify_query("<query>A(0,0,0)</query>", asked)
    y1, fb1 = environment_step(env, c1, asked)
    assert c1["valid"] and not c1["repeated"] and y1 == 1 and fb1 == "1"
    c2 = classify_query("<query>A(0,0,0)</query>", asked)
    assert c2["valid"] and c2["repeated"] and c2["action_id"] == 0
    y2, fb2 = environment_step(env, c2, asked)
    assert y2 == y1 == 1 and fb2 == "1" and list(asked) == [0]   # same bit, no substitution


def test_protocol_frozen_values():
    from interactive_environment import PROTOCOL
    assert PROTOCOL["invalid_query"]["feedback"] == "Invalid query."
    assert PROTOCOL["invalid_query"]["consume_turn"] and not PROTOCOL["invalid_query"]["repair"]
    assert PROTOCOL["repeated_valid_query"]["consume_turn"] and not PROTOCOL["repeated_valid_query"]["free_retry"]
    assert PROTOCOL["malformed_final_guess"]["success_at_18"] == 0
    assert PROTOCOL["eig_wasted_turns"]["invalid"]["eig_optimal"] is False
    assert PROTOCOL["eig_wasted_turns"]["repeated"]["eig_optimal"] is False
