"""Constrained-output policy for the 70B teacher (plan section 10).

Query turns: the allowed output set is the PUBLIC list of legal, not-yet-asked
``<query>C(x0,x1,x2)</query>`` strings (constrained *choice* decoding).  Final
turn: exactly ``<guess>`` + 24 bits + ``</guess>`` (constrained *regex*).  The
constraint only encodes the publicly known action grammar -- no EIG, no
posterior, no hidden state is involved in building it.

With ``none`` the teacher is decoded greedily without a constraint and the raw
output goes through the frozen strict parser (fallback, plan section 10).
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)

from circuit_hypotheses import N_ACTIONS  # noqa: E402
from sft_format import GUESS_RE, action_to_query_text, parse_guess, parse_query  # noqa: E402

GUESS_REGEX = r"<guess>[01]{24}</guess>"
QUERY_MODES = ("choice", "none")
FINAL_MODES = ("regex", "none")
ALL_QUERY_STRINGS: List[str] = [action_to_query_text(a) for a in range(N_ACTIONS)]


def legal_query_choices(asked) -> List[str]:
    """Canonical query strings for every action not yet asked (public information only)."""
    return [action_to_query_text(a) for a in range(N_ACTIONS) if a not in asked]


def constraint_for_query(mode: str, asked) -> Optional[Dict[str, object]]:
    if mode == "choice":
        choices = legal_query_choices(asked)
        if not choices:
            raise RuntimeError("no legal query left (all 24 actions asked)")
        return {"choice": choices}
    if mode == "none":
        return None
    raise ValueError(f"unknown query constraint mode {mode!r}; expected one of {QUERY_MODES}")


def constraint_for_final(mode: str) -> Optional[Dict[str, object]]:
    if mode == "regex":
        return {"regex": GUESS_REGEX}
    if mode == "none":
        return None
    raise ValueError(f"unknown final constraint mode {mode!r}; expected one of {FINAL_MODES}")


def query_is_legal(text: str, asked) -> bool:
    """True iff the stripped text is a canonical, not-yet-asked query."""
    try:
        a = parse_query(text)
    except ValueError:
        return False
    return a not in asked


def guess_is_wellformed(text: str) -> bool:
    try:
        parse_guess(text)
        return True
    except ValueError:
        return False


assert GUESS_RE.pattern == "^<guess>([01]{24})</guess>$" and GUESS_RE.pattern.replace("(", "").replace(")", "") == "^" + GUESS_REGEX + "$", \
    "final regex must equal the frozen strict parser"
