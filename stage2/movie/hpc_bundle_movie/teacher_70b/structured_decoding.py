"""Legal-output policy for the 70B Movie Recommendation teacher (plan section 16.2).

Question turns: the allowed output set is the PUBLIC list of full sentences
``<question>Would you prefer watching A over B?</question>`` for every ORDERED pair
(a, b) of seen titles, a != b, whose UNORDERED pair has not been asked yet
(20 * 19 = 380 strings minus 2 per asked pair).  Final turn: the 40 strings
``<recommend>TITLE</recommend>`` of the unseen titles.  Every string is built by
``sft_format.question_text`` / ``sft_format.recommend_text`` so it equals the SFT
serialisation byte for byte.  The constraint only encodes the publicly known action
grammar -- no utilities, no posterior, no hidden state is involved in building it.

With ``none`` the teacher is decoded greedily without a constraint and the raw
output goes through the frozen strict parsers (fallback; invalid / repeated
questions then consume the turn under the frozen environment rule).
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)

from movie_task import N_SEEN, N_UNSEEN, normalize_title  # noqa: E402
from sft_format import parse_question, parse_recommendation, question_text, recommend_text  # noqa: E402

QUESTION_MODES = ("choice", "none")
FINAL_MODES = ("choice", "none")
N_ORDERED_PAIRS = N_SEEN * (N_SEEN - 1)           # 380


def legal_question_map(seen_titles: Sequence[str], asked_pairs) -> Dict[str, Tuple[int, int]]:
    """{canonical question string: (i, j)} for every ordered pair whose unordered pair was not asked.
    Deterministic order: i ascending, then j ascending (public information only)."""
    seen = [normalize_title(t) for t in seen_titles]
    assert len(seen) == N_SEEN, len(seen)
    asked = {(min(a, b), max(a, b)) for a, b in asked_pairs}
    out: Dict[str, Tuple[int, int]] = {}
    for i in range(N_SEEN):
        for j in range(N_SEEN):
            if i != j and (min(i, j), max(i, j)) not in asked:
                out[question_text(seen[i], seen[j])] = (i, j)
    return out


def legal_recommend_map(unseen_titles: Sequence[str]) -> Dict[str, int]:
    unseen = [normalize_title(t) for t in unseen_titles]
    assert len(unseen) == N_UNSEEN, len(unseen)
    return {recommend_text(t): k for k, t in enumerate(unseen)}


def constraint_for_question(mode: str, seen_titles: Sequence[str], asked_pairs) -> Optional[Dict[str, object]]:
    if mode == "choice":
        m = legal_question_map(seen_titles, asked_pairs)
        if not m:
            raise RuntimeError("no legal question left (all 190 pairs asked)")
        return {"choice": list(m)}
    if mode == "none":
        return None
    raise ValueError(f"unknown question constraint mode {mode!r}; expected one of {QUESTION_MODES}")


def constraint_for_final(mode: str, unseen_titles: Sequence[str]) -> Optional[Dict[str, object]]:
    if mode == "choice":
        return {"choice": list(legal_recommend_map(unseen_titles))}
    if mode == "none":
        return None
    raise ValueError(f"unknown final constraint mode {mode!r}; expected one of {FINAL_MODES}")


def classify_question(text: str, seen_titles: Sequence[str], asked_pairs) -> dict:
    """Exact lookup in the legal set first (constrained outputs), then the frozen strict parser (fallback).
    Returns {title_a, title_b, i, j, valid, repeated, in_legal_set, canonical}."""
    seen = [normalize_title(t) for t in seen_titles]
    stripped = text.strip()
    legal = legal_question_map(seen, asked_pairs)
    if stripped in legal:
        i, j = legal[stripped]
        return {"title_a": seen[i], "title_b": seen[j], "i": i, "j": j, "valid": True, "repeated": False,
                "in_legal_set": True, "canonical": True}
    try:
        a, b = parse_question(stripped, seen)
    except ValueError:
        return {"title_a": None, "title_b": None, "i": None, "j": None, "valid": False, "repeated": False,
                "in_legal_set": False, "canonical": False}
    i, j = seen.index(a), seen.index(b)
    valid = i != j
    asked = {(min(x, y), max(x, y)) for x, y in asked_pairs}
    repeated = bool(valid and (min(i, j), max(i, j)) in asked)
    return {"title_a": a, "title_b": b, "i": i if valid else None, "j": j if valid else None, "valid": valid,
            "repeated": repeated, "in_legal_set": False,
            "canonical": bool(valid and stripped == question_text(a, b))}


def classify_recommendation(text: str, unseen_titles: Sequence[str]) -> dict:
    """{title, idx, valid, in_legal_set, canonical}; idx None = final parse failure."""
    unseen = [normalize_title(t) for t in unseen_titles]
    stripped = text.strip()
    legal = legal_recommend_map(unseen)
    if stripped in legal:
        k = legal[stripped]
        return {"title": unseen[k], "idx": k, "valid": True, "in_legal_set": True, "canonical": True}
    try:
        t = parse_recommendation(stripped)
    except ValueError:
        return {"title": None, "idx": None, "valid": False, "in_legal_set": False, "canonical": False}
    k = unseen.index(t) if t in unseen else None
    return {"title": t, "idx": k, "valid": k is not None, "in_legal_set": False,
            "canonical": bool(k is not None and stripped == recommend_text(t))}


def question_is_legal(text: str, seen_titles: Sequence[str], asked_pairs) -> bool:
    return text.strip() in legal_question_map(seen_titles, asked_pairs)


def recommendation_is_legal(text: str, unseen_titles: Sequence[str]) -> bool:
    return text.strip() in legal_recommend_map(unseen_titles)
