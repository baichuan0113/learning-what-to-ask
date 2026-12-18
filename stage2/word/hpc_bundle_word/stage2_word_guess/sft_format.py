"""D4/D5: the student-visible transcript (one renderer for the SFT compiler, the training smoke test and the evaluator)
and its parsers.

    user      : official instruction with [VOCAB] -> "[W1, W2, ..., W40]" (vocabulary order)
    assistant : <candidates>W, W, ...</candidates>\\n<attempt>WORD</attempt>        (variant "scratchpad", default)
                <attempt>WORD</attempt>                                            (variant "action_only", D6 ablation)
    user      : "green, grey, grey, grey, yellow"   (environment feedback; the episode ends after the correct guess)

Parsers: ``parse_attempt`` = the LAST <attempt>...</attempt> tag (content stripped, upper-cased); ``split_scratchpad``
= a leading <candidates> tag split off (diagnostics only), the rest is the action text.
"""

from __future__ import annotations

import os
import re
import sys
from typing import Dict, List, Optional, Sequence

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from common import INSTRUCTION_PATH, VOCAB_SIZE, load_instruction, prompt_info  # noqa: E402
from feedback import COLOR_NAMES  # noqa: E402  (stage1_word_guess)

SFT_SCHEMA_VERSION = "word_sft_v1"
COMPILER_VERSION = "compile_sft_v1"
VARIANTS = ("scratchpad", "action_only")
VOCAB_PLACEHOLDER = "[VOCAB]"
INVALID_FEEDBACK = "Invalid attempt: guess a word from the vocabulary."
CANDIDATES_TAG = "candidates"
ATTEMPT_TAG = "attempt"
CANDIDATES_RE = re.compile(r"^<candidates>(.*?)</candidates>", re.DOTALL)
ATTEMPT_RE = re.compile(r"<attempt>(.*?)</attempt>", re.DOTALL)
WORD_RE = re.compile(r"^[A-Z]{5}$")


def render_vocab(vocab: Sequence[str]) -> str:
    if len(vocab) != VOCAB_SIZE:
        raise ValueError(f"vocabulary must have {VOCAB_SIZE} words, got {len(vocab)}")
    return "[" + ", ".join(vocab) + "]"


def instruction_message(vocab: Sequence[str], instruction_text: Optional[str] = None) -> str:
    text = load_instruction(INSTRUCTION_PATH) if instruction_text is None else instruction_text
    if text.count(VOCAB_PLACEHOLDER) != 1:
        raise ValueError("instruction template must contain exactly one [VOCAB] placeholder")
    return text.replace(VOCAB_PLACEHOLDER, render_vocab(vocab))


def feedback_text(feedback: Sequence[int]) -> str:
    return ", ".join(COLOR_NAMES[int(y)] for y in feedback)


def candidates_text(words: Sequence[str]) -> str:
    return f"<{CANDIDATES_TAG}>" + ", ".join(words) + f"</{CANDIDATES_TAG}>"


def attempt_text(word: str) -> str:
    return f"<{ATTEMPT_TAG}>{word}</{ATTEMPT_TAG}>"


def assistant_turn(candidate_words: Sequence[str], guess: str, variant: str = "scratchpad") -> str:
    if variant not in VARIANTS:
        raise ValueError(variant)
    if variant == "action_only":
        return attempt_text(guess)
    return candidates_text(candidate_words) + "\n" + attempt_text(guess)


def parse_attempt(text: str) -> str:
    """The LAST <attempt> tag of a raw output -> upper-cased stripped content; ValueError if there is none."""
    hits = ATTEMPT_RE.findall(text)
    if not hits:
        raise ValueError("no <attempt> tag")
    return hits[-1].strip().upper()


def split_scratchpad(raw: str) -> Dict[str, Optional[str]]:
    text = raw.strip()
    m = CANDIDATES_RE.match(text)
    if m:
        return {"candidates": m.group(0), "action": text[m.end():].strip()}
    return {"candidates": None, "action": text}


def parse_candidates(tag_text: str) -> List[str]:
    """'<candidates>A, B</candidates>' -> ['A', 'B'] (upper-cased, stripped; empty tag -> []); ValueError if malformed."""
    m = CANDIDATES_RE.match(tag_text.strip())
    if not m:
        raise ValueError("no leading <candidates> tag")
    body = m.group(1).strip()
    if not body:
        return []
    return [p.strip().upper() for p in body.split(",")]


def build_messages(vocab: Sequence[str], turns: Sequence[dict], variant: str = "scratchpad",
                   instruction_text: Optional[str] = None) -> List[dict]:
    """turns: [{candidates_before: [idx], guess: WORD, feedback_text: str, solved: bool}] in order; the final turn must be
    the solving guess (no feedback message follows it)."""
    if not turns:
        raise ValueError("no turns")
    msgs = [{"role": "user", "content": instruction_message(vocab, instruction_text)}]
    for k, t in enumerate(turns):
        cands = [vocab[int(i)] for i in t["candidates_before"]]
        msgs.append({"role": "assistant", "content": assistant_turn(cands, t["guess"], variant)})
        last = k == len(turns) - 1
        if last:
            if not t.get("solved", True):
                raise ValueError("the final turn must be the solving guess")
        else:
            msgs.append({"role": "user", "content": t["feedback_text"]})
    return msgs


def messages_from_history(vocab: Sequence[str], history: Sequence[Sequence[str]], instruction_text: Optional[str] = None) -> List[dict]:
    """Evaluator prefix: [(assistant_text, feedback_text)]* -> messages ending with the last feedback (generation prompt next).
    For a well-formed scratchpad history this is byte-identical to the SFT prefix of build_messages."""
    msgs = [{"role": "user", "content": instruction_message(vocab, instruction_text)}]
    for assistant_text, fb in history:
        msgs.append({"role": "assistant", "content": assistant_text})
        msgs.append({"role": "user", "content": fb})
    return msgs


def expected_message_count(n_attempts: int) -> int:
    return 2 * int(n_attempts)


def template_info() -> dict:
    return prompt_info(INSTRUCTION_PATH)
