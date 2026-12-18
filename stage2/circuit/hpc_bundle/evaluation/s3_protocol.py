"""Stage-3 evaluation protocol ``s3`` (stage3 plan revision 2, decision D4): tolerate another task's scratchpad,
execute only the native action.

A cross-task student may write the scratchpad dialect of the tasks it was trained on (movie ``<belief>``/``<scores>``,
word ``<feedback>``/``<check>``/``<candidates>``, or a ``<state>`` block) before the action of the task it is evaluated
on.  The frozen Stage-2 parsers of circuit and movie are strict (the whole stripped output must be exactly one action
tag), so every such turn would be scored invalid for a purely serialisational reason.  ``s3`` removes every well-formed
block of a FOREIGN tag -- the scratchpad tags of the other tasks and the other tasks' action tags -- and hands the
remaining text to the task's frozen parser:

* circuit: the v1 strict ``<query>`` / ``<guess>`` parser (``interactive_environment.classify_query`` / ``score_final``);
* movie:   the v2 path (an own leading ``<belief>`` / ``<scores>`` is split off as diagnostics, the rest is judged by the
           v1 strict parsers) under the ordinary v1 prompt;
* word:    the v2 path (own ``<feedback>`` / ``<check>`` / ``<candidates>`` are diagnostics, the LAST ``<attempt>`` is the
           guess) under the official prompt.

Nothing else changes: free prose before an action is still invalid, an unclosed (truncated) block is not removed,
invalid = turn consumed, repeats as frozen.  The removed blocks are kept, in order, in front of the canonical action in
the transcript shown to the model on later turns (the "scratchpad first, then the action" layout of every Stage-2
dialect), so the model sees what it wrote.  Tags are matched case-sensitively in lower case, as written in the SFT sets.

This file is the reference copy (stage3/evaluation/s3_protocol/s3_protocol.py).  The copy inside each Stage-2 evaluator
directory must be byte-identical (checked by stage3/evaluation/preflight_s3.py).  The task-specific wrappers import the
evaluator's frozen modules lazily, so the reference copy imports without them.
"""

from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple

S3_VERSION = "s3_protocol_v1"
TASKS = ("circuit", "movie", "word")
SCRATCHPAD_TAGS = ("belief", "scores", "feedback", "check", "candidates", "state")
ACTION_TAGS = {"circuit": ("query", "guess"), "movie": ("question", "recommend"), "word": ("attempt",)}
OWN_SCRATCHPAD = {"circuit": (), "movie": ("belief", "scores"), "word": ("feedback", "check", "candidates")}
# decoding budgets (new tokens) of the s3 protocol, plan section 5: a foreign state may precede the action
BUDGETS = {"circuit": {"query_max_new_tokens": 256, "final_max_new_tokens": 128},
           "movie": {"question_max_new_tokens": 256, "final_max_new_tokens": 640},
           "word": {"max_new_tokens": 1024}}
# the ordinary prompt of each task under s3 (plan D3)
PROMPTS = {"circuit": "prompts (the Stage-2 system prompt)", "movie": "prompts (v1; the v2 belief instruction is excluded)",
           "word": "prompts/word_guess_instruction.txt (official prompt, no system message)"}


def foreign_tags(task: str) -> Tuple[str, ...]:
    """Tags removed under s3 for ``task``: all scratchpad tags that are not the task's own + the other tasks' action tags."""
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}")
    own = set(ACTION_TAGS[task]) | set(OWN_SCRATCHPAD[task])
    out = [t for t in SCRATCHPAD_TAGS if t not in own]
    for other in TASKS:
        if other != task:
            out += [a for a in ACTION_TAGS[other] if a not in own and a not in out]
    return tuple(out)


_RX: Dict[str, "re.Pattern[str]"] = {}


def _foreign_re(task: str) -> "re.Pattern[str]":
    if task not in _RX:
        alt = "|".join(re.escape(t) for t in foreign_tags(task))
        _RX[task] = re.compile(rf"<(?P<t>{alt})>.*?</(?P=t)>", re.DOTALL)
    return _RX[task]


def strip_foreign_blocks(raw: str, task: str) -> Dict[str, object]:
    """Remove every well-formed ``<tag>...</tag>`` block whose tag is foreign to ``task``.

    Returns {text: the stripped remainder, blocks: [(tag, block_text), ...] in order of appearance,
    foreign_tags: [tag, ...], foreign_chars: characters removed}."""
    blocks: List[Tuple[str, str]] = []

    def _sub(m):
        blocks.append((m.group("t"), m.group(0)))
        return "\n"

    text = _foreign_re(task).sub(_sub, raw)
    if blocks:                                       # collapse only the blank lines left behind by removed blocks
        text = re.sub(r"\n[ \t]*\n+", "\n", text)
    text = text.strip()                              # no block -> the frozen parsers see exactly raw.strip() (identity)
    return {"text": text, "blocks": blocks, "foreign_tags": [t for t, _ in blocks],
            "foreign_chars": int(sum(len(b) for _, b in blocks))}


def s3_fields(s: Dict[str, object]) -> Dict[str, object]:
    """The per-turn record fields of the s3 protocol."""
    return {"s3_foreign_tags": list(s["foreign_tags"]), "s3_foreign_chars": int(s["foreign_chars"]),
            "s3_had_foreign": bool(s["blocks"])}


def transcript_with_blocks(blocks: Sequence[Tuple[str, str]], canonical_action: str) -> str:
    """Removed blocks (as written, in order) + newline + the canonical action = the assistant turn kept in the history."""
    head = "\n".join(b for _, b in blocks)
    return head + ("\n" + canonical_action if canonical_action else "")


def protocol_doc(task: str) -> dict:
    """The s3 entry written next to the frozen PROTOCOL into evaluation_protocol.json."""
    return {"version": S3_VERSION, "task": task, "foreign_tags_removed": list(foreign_tags(task)),
            "native_action_tags": list(ACTION_TAGS[task]), "own_scratchpad_tags": list(OWN_SCRATCHPAD[task]),
            "budgets": dict(BUDGETS[task]), "prompt": PROMPTS[task],
            "rule": "well-formed blocks of the foreign tags are removed anywhere in the raw output; the remainder is judged by "
                    "the task's frozen parser (circuit: v1 strict; movie: v2 path under the v1 prompt; word: v2 path); free prose "
                    "before the action stays invalid; an unclosed block is not removed; invalid = turn consumed; repeats as frozen",
            "transcript": "removed blocks (as written, in order) + newline + the canonical action for a valid turn; the raw "
                          "stripped output for an invalid turn",
            "diagnostics": "per turn: s3_foreign_tags (in order), s3_foreign_chars, s3_had_foreign"}


# ---------------------------------------------------------------------------
# task-specific wrappers (lazy imports of the evaluator's frozen modules; only usable inside an evaluator directory)
# ---------------------------------------------------------------------------
def classify_query_s3(raw_output: str, asked: dict) -> dict:
    """Circuit query turn under s3: strip foreign blocks, then the frozen strict classify_query."""
    from interactive_environment import classify_query
    s = strip_foreign_blocks(raw_output, "circuit")
    cls = classify_query(s["text"], asked)
    cls.update(s3_fields(s))
    return cls


def score_final_s3(raw_final_output: str, theta_star) -> dict:
    """Circuit final guess under s3: strip foreign blocks, then the frozen strict score_final."""
    from interactive_environment import score_final
    s = strip_foreign_blocks(raw_final_output, "circuit")
    fin = score_final(s["text"], theta_star)
    fin.update(s3_fields(s))
    return fin


def classify_question_s3(raw_output: str, seen_titles: Sequence[str]) -> dict:
    """Movie question turn under s3: strip foreign blocks, then the frozen v2 classify_question (own belief = diagnostics)."""
    from interactive_environment import classify_question
    s = strip_foreign_blocks(raw_output, "movie")
    cls = classify_question(s["text"], seen_titles, "v2")
    cls["protocol"] = "s3"
    if s["blocks"]:
        cls["transcript_text"] = transcript_with_blocks(s["blocks"], cls["transcript_text"]) if cls["valid"] else raw_output.strip()
        cls["raw_equals_canonical"] = False
    cls.update(s3_fields(s))
    return cls


def score_final_movie_s3(raw_final_output: str, env) -> dict:
    """Movie recommendation under s3: strip foreign blocks, then the frozen v2 score_final."""
    from interactive_environment import score_final
    s = strip_foreign_blocks(raw_final_output, "movie")
    fin = score_final(s["text"], env, "v2")
    fin["protocol"] = "s3"
    fin.update(s3_fields(s))
    return fin


def make_word_env_s3(ep: dict, max_turns: int):
    """Word environment under s3: the frozen LLMWordEnv on the v2 path whose classify() first strips foreign blocks."""
    from interactive_environment import LLMWordEnv

    class LLMWordEnvS3(LLMWordEnv):
        def __init__(self, ep, max_turns):
            super().__init__(ep, max_turns, "v2")
            self.s3 = True

        def classify(self, raw_output: str) -> dict:
            s = strip_foreign_blocks(raw_output, "word")
            cls = self._classify_v2(s["text"])
            if s["blocks"]:
                cls["transcript_text"] = transcript_with_blocks(s["blocks"], cls["transcript_text"]) if cls["valid"] else raw_output.strip()
                cls["raw_equals_canonical"] = False
            cls.update(s3_fields(s))
            return cls

    return LLMWordEnvS3(ep, max_turns)
