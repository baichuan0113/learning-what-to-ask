"""Unit tests of the canonical envelope (stage3 Track C).  python -m pytest stage3/evaluation/c_protocol -q"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c_protocol import (canonical_turn, canonicalize_assistant, decanonicalize_assistant, native_to_canonical,  # noqa: E402
                        split_canonical, to_native, WRAPPER)

CIRCUIT_Q = "<query>C(0,0,1)</query>"
CIRCUIT_F = "<guess>001101110001001100110111</guess>"
MOVIE_Q = "<belief>0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45</belief>\n<question>Would you prefer watching The Hidden Voyage over The Marble Oracle?</question>"
MOVIE_F = "<belief>0.36, 0.65, 0.46, 0.39, 0.68, 0.39, 0.23, 0.63</belief>\n<scores>Shadows of the Hidden Valley: 4.33; The Iron Wolf's Lament: 3.91</scores>\n<recommend>Beneath the Golden Comet</recommend>"
WORD_1 = "<candidates>L U N G E, P A P E R</candidates>\n<attempt>SPITE</attempt>"
WORD_2 = "<feedback>S grey, P grey, I green, T grey, E yellow</feedback>\n<check>L U N G E: I green@3 -> out; D R I E R: ok</check>\n<candidates>D R I E R</candidates>\n<attempt>DRIER</attempt>"


def test_serialisation():
    assert canonical_turn(None, "C(0,0,1)") == "<action>C(0,0,1)</action>"
    assert canonical_turn([("belief", "0.1, 0.2")], "Q?") == "<state>\nbelief: 0.1, 0.2\n</state>\n<action>Q?</action>"
    with pytest.raises(ValueError):
        canonical_turn([("belief", "a\nb")], "x")
    with pytest.raises(ValueError):
        canonical_turn(None, "a\nb")


@pytest.mark.parametrize("task,native", [("circuit", CIRCUIT_Q), ("circuit", CIRCUIT_F), ("movie", MOVIE_Q), ("movie", MOVIE_F), ("word", WORD_1), ("word", WORD_2)])
def test_roundtrip(task, native):
    c = canonicalize_assistant(task, native)
    assert c.startswith("<state>\n") or c.startswith("<action>")
    assert c.count("<action>") == 1 and "<query>" not in c and "<attempt>" not in c and "<question>" not in c
    assert decanonicalize_assistant(task, c) == native
    assert native_to_canonical(task, native) == c


def test_canonical_forms():
    assert canonicalize_assistant("circuit", CIRCUIT_Q) == "<action>C(0,0,1)</action>"
    assert canonicalize_assistant("movie", MOVIE_Q) == ("<state>\nbelief: 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45\n</state>\n"
                                                       "<action>Would you prefer watching The Hidden Voyage over The Marble Oracle?</action>")
    assert canonicalize_assistant("movie", MOVIE_F).startswith("<state>\nbelief: 0.36") and "\nscores: Shadows of the Hidden Valley: 4.33; " in canonicalize_assistant("movie", MOVIE_F)
    assert canonicalize_assistant("movie", MOVIE_F).endswith("</state>\n<action>Beneath the Golden Comet</action>")
    assert canonicalize_assistant("word", WORD_1) == "<state>\ncandidates: L U N G E, P A P E R\n</state>\n<action>SPITE</action>"
    assert canonicalize_assistant("word", WORD_2) == ("<state>\nfeedback: S grey, P grey, I green, T grey, E yellow\ncheck: L U N G E: I green@3 -> out; D R I E R: ok\n"
                                                     "candidates: D R I E R\n</state>\n<action>DRIER</action>")
    with pytest.raises(ValueError):
        canonicalize_assistant("circuit", "<query>C(0,0,1)</query>\n")          # not stripped
    with pytest.raises(ValueError):
        canonicalize_assistant("circuit", "prose <query>C(0,0,1)</query>")
    with pytest.raises(ValueError):
        canonicalize_assistant("movie", "<question>Q?</question>\n<belief>x</belief>")   # wrong order
    with pytest.raises(ValueError):
        decanonicalize_assistant("word", "<state>\ncandidates: A\nfeedback: B\n</state>\n<action>W</action>")   # wrong key order


def test_split_strict_and_lenient():
    s = split_canonical("  <state>\nbelief: 0.1\n</state>\n<action>Q?</action>\n")
    assert s["state_lines"] == [("belief", "0.1")] and s["action_payload"] == "Q?" and s["state_ok"]
    s = split_canonical("<action>Q?</action> trailing")
    assert s["action_payload"] is None and s["action_anywhere"]
    assert split_canonical("<action>Q?</action> trailing", strict=False)["action_payload"] == "Q?"
    assert split_canonical("<action>A</action>\n<action>B</action>", strict=False)["action_payload"] == "B"
    assert split_canonical("<action>A</action>\n<action>B</action>", strict=True)["action_payload"] is None
    s = split_canonical("<state>\ngarbage line\nbelief: 0.2\n</state>\n<action>Q</action>")
    assert not s["state_ok"] and s["state_lines"] == [("belief", "0.2")] and s["action_payload"] == "Q"
    s = split_canonical("<state>\n</state>\n<action>Q</action>")
    assert s["state"] is not None and s["state_lines"] == [] and s["state_ok"]
    s = split_canonical("<query>C(0,0,1)</query>")
    assert s["action_payload"] is None and s["native_tags_found"] == ["query"]
    s = split_canonical("<state>\nbelief: 0.1\n</state>")                       # state without action
    assert s["action_payload"] is None and s["state_lines"] == [("belief", "0.1")]


def test_to_native():
    n = to_native("circuit", "<action>C(0,0,1)</action>", "query")
    assert n["native_text"] == "<query>C(0,0,1)</query>" and n["fields"]["c_action_found"] and not n["fields"]["c_state_present"]
    n = to_native("circuit", "<action>" + "0" * 24 + "</action>", "final")
    assert n["native_text"] == "<guess>" + "0" * 24 + "</guess>"
    n = to_native("movie", "<state>\nbelief: 0.1, 0.2\n</state>\n<action>Would you prefer watching A over B?</action>", "query")
    assert n["native_text"] == "<belief>0.1, 0.2</belief>\n<question>Would you prefer watching A over B?</question>"
    assert n["fields"]["c_state_keys"] == ["belief"] and n["fields"]["c_unknown_state_keys"] == []
    n = to_native("movie", "<state>\nbelief: 0.1\nscores: A: 1.00; B: 2.00\n</state>\n<action>B</action>", "final")
    assert n["native_text"] == "<belief>0.1</belief>\n<scores>A: 1.00; B: 2.00</scores>\n<recommend>B</recommend>"
    n = to_native("word", "<state>\nfeedback: S grey\ncheck: X: ok\ncandidates: A B C D E\n</state>\n<action>ABCDE</action>", "query")
    assert n["native_text"] == "<feedback>S grey</feedback>\n<check>X: ok</check>\n<candidates>A B C D E</candidates>\n<attempt>ABCDE</attempt>"
    # foreign state keys on a task are reported, not converted; a circuit state is not converted at all
    n = to_native("circuit", "<state>\ncandidates: A\n</state>\n<action>A(0,0,0)</action>", "query")
    assert n["native_text"] == "<query>A(0,0,0)</query>" and n["fields"]["c_unknown_state_keys"] == ["candidates"] and n["fields"]["c_state_present"]
    n = to_native("movie", "<state>\ncandidates: A\nbelief: 0.1\n</state>\n<action>Q</action>", "query")
    assert n["native_text"] == "<belief>0.1</belief>\n<question>Q</question>" and n["fields"]["c_unknown_state_keys"] == ["candidates"]
    # no action -> the frozen parser sees the raw text (invalid); a native tag is not accepted under c
    n = to_native("circuit", "<query>C(0,0,1)</query>", "query")
    assert n["native_text"] == "" and not n["fields"]["c_action_found"] and n["fields"]["c_native_tags_found"] == ["query"]
    n = to_native("circuit", "I think <action>C(0,0,1)</action>", "query")
    assert not n["fields"]["c_action_found"] and n["fields"]["c_action_anywhere"] and n["native_text"] == ""
    # word: last action wins, prose tolerated (frozen rule)
    n = to_native("word", "hmm <action>ABCDE</action> no, <action>FGHIJ</action>", "query")
    assert n["native_text"] == "<attempt>FGHIJ</attempt>"


def test_wrapper_text():
    assert WRAPPER.startswith("You are solving a sequential information-seeking task.") and "<state>" in WRAPPER and "<action>" in WRAPPER
    assert "belief" not in WRAPPER and "circuit" not in WRAPPER.lower() and "movie" not in WRAPPER.lower() and "word" not in WRAPPER.lower().split()
