"""v2 letter-level scratchpad (stepbystep/stage2_word_guess_v2_letter_scratchpad_proposal.md): one renderer for the SFT
compiler (compile_sft_v2.py), the training smoke test and the evaluator (protocol "v2" conditions).  The v1 module
sft_format.py is hash-frozen and untouched; this module reuses its instruction renderer, attempt tag and parsers.

    user      : official instruction with [VOCAB]                                        (unchanged, sft_format)
    assistant : turn 1   <candidates>R A D O N, R E T R O, ...</candidates>\\n<attempt>ENACT</attempt>
                turn >=2 <feedback>E grey, N grey, A grey, C grey, T green</feedback>
                         <check>R A D O N: N grey -> out; F R O S T: ok; ...</check>      (every word of the PREVIOUS candidates line)
                         <candidates>F R O S T, S H I R T</candidates>
                         <attempt>FROST</attempt>
    user      : "grey, grey, grey, grey, green"                                             (unchanged environment feedback)

Words inside <candidates> and <check> are spelled letter by letter ("F R O S T": one token per letter with Llama's BPE);
<attempt> keeps the packed word (the evaluator parses the LAST <attempt> tag exactly as for v1).  The <check> reason is
the first violated simple constraint (green position / single-occurrence grey letter / yellow letter) or "pattern" when
only the two-pass duplicate rule rejects the word; "ok" iff the word is consistent under the exact rule.  Reasons are
hints for the student; the candidates line stays the exact consistent set (asserted by the compiler and the tests).
"""

from __future__ import annotations

import os
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from common import WORD_LENGTH  # noqa: E402
from feedback import COLOR_NAMES, GRAY, GREEN, YELLOW, encode, wordle_feedback  # noqa: E402  (stage1_word_guess)
from sft_format import (ATTEMPT_TAG, CANDIDATES_TAG, attempt_text, instruction_message, parse_attempt)  # noqa: E402

SFT_SCHEMA_VERSION_V2 = "word_sft_v2"
COMPILER_VERSION_V2 = "compile_sft_v2"
VARIANT_V2 = "scratchpad_v2"
FEEDBACK_TAG = "feedback"
CHECK_TAG = "check"
SCRATCHPAD_TAG_PREFIXES_V2 = (f"<{FEEDBACK_TAG}>", f"<{CANDIDATES_TAG}>")      # an assistant turn starts with one of these
NAME_TO_CODE = {v: k for k, v in COLOR_NAMES.items()}
REASON_PATTERN = "pattern"
_LEAD_RE = re.compile(r"^\s*(?:<feedback>(?P<fb>.*?)</feedback>\s*)?(?:<check>(?P<ck>.*?)</check>\s*)?(?:<candidates>(?P<cd>.*?)</candidates>\s*)?(?P<rest>.*)$",
                      re.DOTALL)
_PAIR_RE = re.compile(r"^([A-Z]) (grey|yellow|green)$")
_ENTRY_RE = re.compile(r"^(?P<word>[A-Z](?: [A-Z]){4}): (?P<reason>.+?)$")


# ----------------------------------------------------------------------------- rendering
def spell(word: str) -> str:
    return " ".join(word.upper())


def unspell(text: str) -> str:
    return re.sub(r"\s+", "", text).upper()


def candidates_text_v2(words: Sequence[str]) -> str:
    return f"<{CANDIDATES_TAG}>" + ", ".join(spell(w) for w in words) + f"</{CANDIDATES_TAG}>"


def feedback_pairs(guess: str, feedback: Sequence[int]) -> List[Tuple[str, str]]:
    if len(guess) != WORD_LENGTH or len(feedback) != WORD_LENGTH:
        raise ValueError("guess and feedback must have five entries")
    return [(guess[i].upper(), COLOR_NAMES[int(feedback[i])]) for i in range(WORD_LENGTH)]


def feedback_line(guess: str, feedback: Sequence[int]) -> str:
    return f"<{FEEDBACK_TAG}>" + ", ".join(f"{l} {c}" for l, c in feedback_pairs(guess, feedback)) + f"</{FEEDBACK_TAG}>"


def check_reason(word: str, guess: str, feedback: Sequence[int]) -> str:
    """'ok' iff feedback(word, guess) == feedback (exact two-pass rule); otherwise the first violated simple constraint."""
    word, guess = word.upper(), guess.upper()
    fb = [int(y) for y in feedback]
    if encode(wordle_feedback(word, guess)) == encode(fb):
        return "ok"
    counts = {ch: guess.count(ch) for ch in set(guess)}
    for i in range(WORD_LENGTH):
        if fb[i] == GREEN and word[i] != guess[i]:
            return f"{guess[i]} green@{i + 1}"
    for i in range(WORD_LENGTH):
        if fb[i] == GRAY and counts[guess[i]] == 1 and guess[i] in word:
            return f"{guess[i]} grey"
    for i in range(WORD_LENGTH):
        if fb[i] == YELLOW and (guess[i] not in word or word[i] == guess[i]):
            return f"{guess[i]} yellow@{i + 1}"
    return REASON_PATTERN


def check_entries(prev_words: Sequence[str], guess: str, feedback: Sequence[int]) -> List[Tuple[str, str, str]]:
    """[(word, reason, verdict)] for every word of the previous candidates line, in order; verdict 'ok' | 'out'."""
    out = []
    for w in prev_words:
        r = check_reason(w, guess, feedback)
        out.append((w.upper(), r, "ok" if r == "ok" else "out"))
    return out


def check_line_from_entries(entries: Sequence[Tuple[str, str, str]]) -> str:
    parts = [f"{spell(w)}: ok" if v == "ok" else f"{spell(w)}: {r} -> out" for w, r, v in entries]
    return f"<{CHECK_TAG}>" + "; ".join(parts) + f"</{CHECK_TAG}>"


def check_line(prev_words: Sequence[str], guess: str, feedback: Sequence[int]) -> str:
    return check_line_from_entries(check_entries(prev_words, guess, feedback))


def assistant_turn_v2(cand_words: Sequence[str], guess: str, prev_words: Optional[Sequence[str]] = None,
                      prev_guess: Optional[str] = None, prev_feedback: Optional[Sequence[int]] = None) -> str:
    """Turn 1: candidates + attempt.  Turn >= 2 (prev_* given): feedback + check + candidates + attempt."""
    if prev_guess is None:
        return candidates_text_v2(cand_words) + "\n" + attempt_text(guess)
    assert prev_words is not None and prev_feedback is not None
    return (feedback_line(prev_guess, prev_feedback) + "\n" + check_line(prev_words, prev_guess, prev_feedback) + "\n"
            + candidates_text_v2(cand_words) + "\n" + attempt_text(guess))


def feedback_ints_from_text(text: str) -> List[int]:
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != WORD_LENGTH or any(p not in NAME_TO_CODE for p in parts):
        raise ValueError(f"not a five-colour feedback string: {text!r}")
    return [NAME_TO_CODE[p] for p in parts]


def build_messages_v2(vocab: Sequence[str], turns: Sequence[dict], instruction_text: Optional[str] = None) -> List[dict]:
    """turns: [{candidates_before: [idx], guess: WORD, feedback_text: str, solved: bool}] (as compile_sft.compile_record);
    the final turn must be the solving guess.  The check line of turn t visits the candidates line of turn t-1."""
    if not turns:
        raise ValueError("no turns")
    msgs = [{"role": "user", "content": instruction_message(vocab, instruction_text)}]
    prev_words = prev_guess = prev_fb = None
    for k, t in enumerate(turns):
        cands = [vocab[int(i)] for i in t["candidates_before"]]
        msgs.append({"role": "assistant", "content": assistant_turn_v2(cands, t["guess"], prev_words, prev_guess, prev_fb)})
        last = k == len(turns) - 1
        if last:
            if not t.get("solved", True):
                raise ValueError("the final turn must be the solving guess")
        else:
            msgs.append({"role": "user", "content": t["feedback_text"]})
            prev_words, prev_guess, prev_fb = cands, t["guess"], feedback_ints_from_text(t["feedback_text"])
    return msgs


# ----------------------------------------------------------------------------- parsing
def split_scratchpad_v2(raw: str) -> Dict[str, Optional[str]]:
    """Leading <feedback>? <check>? <candidates>? tags (in this order) -> their tag texts; 'action' = the rest."""
    m = _LEAD_RE.match(raw.strip())
    assert m is not None
    fb, ck, cd = m.group("fb"), m.group("ck"), m.group("cd")
    return {"feedback": (f"<{FEEDBACK_TAG}>{fb}</{FEEDBACK_TAG}>" if fb is not None else None),
            "check": (f"<{CHECK_TAG}>{ck}</{CHECK_TAG}>" if ck is not None else None),
            "candidates": (f"<{CANDIDATES_TAG}>{cd}</{CANDIDATES_TAG}>" if cd is not None else None),
            "action": m.group("rest").strip()}


def _body(tag_text: str, tag: str) -> str:
    t = tag_text.strip()
    if not (t.startswith(f"<{tag}>") and t.endswith(f"</{tag}>")):
        raise ValueError(f"no <{tag}> tag")
    return t[len(tag) + 2: -(len(tag) + 3)].strip()


def parse_candidates_v2(tag_text: str) -> List[str]:
    """'<candidates>F R O S T, S H I R T</candidates>' -> ['FROST', 'SHIRT'] (packed words accepted too; empty -> [])."""
    body = _body(tag_text, CANDIDATES_TAG)
    if not body:
        return []
    return [unspell(p) for p in body.split(",")]


def parse_feedback_line(tag_text: str) -> List[Tuple[str, str]]:
    body = _body(tag_text, FEEDBACK_TAG)
    parts = [p.strip() for p in body.split(",")]
    pairs = []
    for p in parts:
        m = _PAIR_RE.match(p)
        if not m:
            raise ValueError(f"malformed feedback pair {p!r}")
        pairs.append((m.group(1), m.group(2)))
    if len(pairs) != WORD_LENGTH:
        raise ValueError(f"{len(pairs)} feedback pairs, expected {WORD_LENGTH}")
    return pairs


def parse_check_line(tag_text: str) -> List[Tuple[str, str, str]]:
    """'<check>R A D O N: N grey -> out; F R O S T: ok</check>' -> [('RADON', 'N grey', 'out'), ('FROST', 'ok', 'ok')]."""
    body = _body(tag_text, CHECK_TAG)
    if not body:
        return []
    out = []
    for e in body.split(";"):
        e = e.strip()
        m = _ENTRY_RE.match(e)
        if not m:
            raise ValueError(f"malformed check entry {e!r}")
        reason = m.group("reason").strip()
        if reason == "ok":
            out.append((unspell(m.group("word")), "ok", "ok"))
        elif reason.endswith(" -> out"):
            out.append((unspell(m.group("word")), reason[: -len(" -> out")].strip(), "out"))
        else:
            raise ValueError(f"malformed check verdict {e!r}")
    return out


def canonical_turn_v2(pairs: Optional[Sequence[Tuple[str, str]]], entries: Optional[Sequence[Tuple[str, str, str]]],
                      cand_words: Sequence[str], guess: str) -> str:
    """Re-render a parsed v2 output (whitespace/case normalised, content as the model wrote it)."""
    parts = []
    if pairs is not None:
        parts.append(f"<{FEEDBACK_TAG}>" + ", ".join(f"{l} {c}" for l, c in pairs) + f"</{FEEDBACK_TAG}>")
    if entries is not None:
        parts.append(check_line_from_entries(entries))
    parts.append(candidates_text_v2(cand_words))
    parts.append(attempt_text(guess))
    return "\n".join(parts)


def expected_message_count(n_attempts: int) -> int:
    return 2 * int(n_attempts)


__all__ = ["SFT_SCHEMA_VERSION_V2", "COMPILER_VERSION_V2", "VARIANT_V2", "FEEDBACK_TAG", "CHECK_TAG", "SCRATCHPAD_TAG_PREFIXES_V2",
           "ATTEMPT_TAG", "CANDIDATES_TAG", "spell", "unspell", "candidates_text_v2", "feedback_pairs", "feedback_line", "check_reason",
           "check_entries", "check_line", "check_line_from_entries", "assistant_turn_v2", "feedback_ints_from_text", "build_messages_v2",
           "split_scratchpad_v2", "parse_candidates_v2", "parse_feedback_line", "parse_check_line", "canonical_turn_v2", "parse_attempt",
           "expected_message_count"]
