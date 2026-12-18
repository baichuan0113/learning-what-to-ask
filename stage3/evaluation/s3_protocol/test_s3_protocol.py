"""Unit tests of the task-agnostic part of the s3 protocol (no evaluator imports).  Run:
    python -m pytest stage3/evaluation/s3_protocol -q -p no:cacheprovider"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from s3_protocol import (ACTION_TAGS, BUDGETS, OWN_SCRATCHPAD, SCRATCHPAD_TAGS, TASKS, foreign_tags,  # noqa: E402
                         protocol_doc, s3_fields, strip_foreign_blocks, transcript_with_blocks)


def test_foreign_tag_sets():
    assert foreign_tags("circuit") == ("belief", "scores", "feedback", "check", "candidates", "state", "question", "recommend", "attempt")
    assert foreign_tags("movie") == ("feedback", "check", "candidates", "state", "query", "guess", "attempt")
    assert foreign_tags("word") == ("belief", "scores", "state", "query", "guess", "question", "recommend")
    for t in TASKS:                                        # a task never strips its own action or scratchpad tags
        assert not (set(foreign_tags(t)) & (set(ACTION_TAGS[t]) | set(OWN_SCRATCHPAD[t])))
        assert set(foreign_tags(t)) <= set(SCRATCHPAD_TAGS) | {a for o in TASKS for a in ACTION_TAGS[o]}


def test_native_outputs_are_untouched():
    for task, raw in (("circuit", "<query>C(0,0,1)</query>"), ("circuit", "<guess>000000000000111111111111</guess>"),
                      ("movie", "<belief>0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45</belief>\n<question>Would you prefer watching A over B?</question>"),
                      ("word", "<feedback>S grey, P grey</feedback>\n<check>L U N G E: ok</check>\n<candidates>L U N G E</candidates>\n<attempt>LUNGE</attempt>"),
                      ("circuit", "I think <query>A(1,1,1)</query> is best"), ("movie", "Would you prefer watching A over B?")):
        s = strip_foreign_blocks(raw, task)
        assert s["text"] == raw.strip() and s["blocks"] == [] and s["foreign_chars"] == 0 and not s3_fields(s)["s3_had_foreign"]


def test_foreign_state_before_native_action_is_removed():
    raw = "<belief>0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45</belief>\n<query>C(0,0,1)</query>"
    s = strip_foreign_blocks(raw, "circuit")
    assert s["text"] == "<query>C(0,0,1)</query>" and s["foreign_tags"] == ["belief"] and s["foreign_chars"] == len(raw.split("\n")[0])
    raw = "<feedback>A grey</feedback>\n<check>L U N G E: ok; A N K L E: A grey -> out</check>\n<candidates>L U N G E</candidates>\n<question>Would you prefer watching A over B?</question>"
    s = strip_foreign_blocks(raw, "movie")
    assert s["text"] == "<question>Would you prefer watching A over B?</question>" and s["foreign_tags"] == ["feedback", "check", "candidates"]
    raw = "<belief>0.1, 0.2</belief>\n<scores>A: 1.00; B: 2.00</scores>\n<attempt>LUNGE</attempt>"
    s = strip_foreign_blocks(raw, "word")
    assert s["text"] == "<attempt>LUNGE</attempt>" and s["foreign_tags"] == ["belief", "scores"]
    raw = "<state>\ncandidates: L U N G E\n</state>\n<attempt>LUNGE</attempt>"
    assert strip_foreign_blocks(raw, "word")["text"] == "<attempt>LUNGE</attempt>"


def test_blocks_anywhere_and_adjacent():
    s = strip_foreign_blocks("<belief>x</belief><query>A(0,0,0)</query>", "circuit")
    assert s["text"] == "<query>A(0,0,0)</query>"
    s = strip_foreign_blocks("<query>A(0,0,0)</query>\n<state>after</state>", "circuit")
    assert s["text"] == "<query>A(0,0,0)</query>" and s["foreign_tags"] == ["state"]
    s = strip_foreign_blocks("<candidates>x</candidates>\n\n\n<belief>y</belief>\n\n<query>A(0,0,0)</query>", "circuit")
    assert s["text"] == "<query>A(0,0,0)</query>" and s["foreign_tags"] == ["candidates", "belief"]


def test_prose_unclosed_and_case_stay_invalid_material():
    s = strip_foreign_blocks("Sure! <belief>x</belief> Here: <query>A(0,0,0)</query>", "circuit")
    assert s["text"] == "Sure! \n Here: <query>A(0,0,0)</query>".replace("\n ", "\n").strip() or "Sure!" in s["text"]   # prose remains
    assert "<belief>" not in s["text"]
    s = strip_foreign_blocks("<check>never closed ... <query>A(0,0,0)</query>", "circuit")
    assert s["text"].startswith("<check>") and s["blocks"] == []                          # unclosed block is not removed
    s = strip_foreign_blocks("<Belief>x</Belief>\n<query>A(0,0,0)</query>", "circuit")
    assert s["blocks"] == [] and s["text"].startswith("<Belief>")                          # case-sensitive
    s = strip_foreign_blocks("<attempt>A</attempt>", "circuit")                            # other task's action tag = foreign
    assert s["text"] == "" and s["foreign_tags"] == ["attempt"]


def test_transcript_and_doc():
    blocks = [("belief", "<belief>x</belief>"), ("scores", "<scores>y</scores>")]
    assert transcript_with_blocks(blocks, "<query>A(0,0,0)</query>") == "<belief>x</belief>\n<scores>y</scores>\n<query>A(0,0,0)</query>"
    assert transcript_with_blocks(blocks, "") == "<belief>x</belief>\n<scores>y</scores>"
    for t in TASKS:
        d = protocol_doc(t)
        assert d["budgets"] == BUDGETS[t] and d["foreign_tags_removed"] == list(foreign_tags(t)) and d["task"] == t
