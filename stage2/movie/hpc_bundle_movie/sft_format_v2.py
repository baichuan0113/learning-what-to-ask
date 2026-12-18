"""v2 (reasoning-distilled) chat format = the frozen v1 format (sft_format.py, untouched) plus a belief scratchpad
(v2 plan sections 3-4, decisions D1-D5):

  question turn : <belief>w1, ..., w8</belief>\n<question>Would you prefer watching A over B?</question>
  final turn    : <belief>...</belief>\n<scores>TITLE: S; ... (40 unseen movies, listed order)</scores>\n<recommend>TITLE</recommend>

The belief is the TEACHER's posterior mean after the answers so far (master trace ``theta_hat_by_turn``, raw scale
[0, 0.9]), rounded to 2 decimals; the scores are the written belief . attribute row, rounded to 2 decimals.  Variant
"v2a" = v1 question turns + the v2 final turn (ablation D9).  One parser (split_scratchpad) serves the SFT validator,
the training smoke test and the v2 evaluator; the action after the scratchpad is parsed by the v1 parsers.
"""

from __future__ import annotations

import os
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from movie_task import ATTRIBUTES, N_ATTR, N_UNSEEN, QUESTION_BUDGET, normalize_title  # noqa: E402
from sft_format import (answer_text, config_message, load_prompts, parse_question, parse_recommendation,  # noqa: E402
                        question_text, recommend_text)

PROMPT_DIR_V2 = os.path.join(HERE, "prompts_v2")
INSTRUCTION_PATH_V2 = os.path.join(PROMPT_DIR_V2, "movie_recommendation_instruction.txt")
LAST_TURN_PATH_V2 = os.path.join(PROMPT_DIR_V2, "movie_recommendation_last_turn_prompt.txt")

SFT_SCHEMA_VERSION_V2 = "movie_sft_v2"
COMPILER_VERSION_V2 = "compile_sft_dataset_v2"
VARIANTS = ("v2", "v2a")                 # v2: belief every turn + final scores; v2a: v1 questions + v2 final turn
BELIEF_DECIMALS = 2
SCORE_DECIMALS = 2
THETA_MIN, THETA_MAX = 0.0, 0.9
BELIEF_SOURCE = "teacher_theta_hat_by_turn"
BELIEF_RE = re.compile(r"^<belief>(.*?)</belief>", re.DOTALL)
SCORES_RE = re.compile(r"^<scores>(.*?)</scores>", re.DOTALL)
_NUM = r"[0-9]+\.[0-9]{2}"


def load_prompts_v2() -> Dict[str, str]:
    p = load_prompts(INSTRUCTION_PATH_V2, LAST_TURN_PATH_V2)        # template hash != v1 (different texts)
    p["protocol"] = "v2"
    return p


# ---------------------------------------------------------------------------
# belief
# ---------------------------------------------------------------------------
def round_belief(theta: Sequence[float]) -> List[float]:
    if len(theta) != N_ATTR:
        raise ValueError(f"belief must have {N_ATTR} entries, got {len(theta)}")
    out = [round(float(x) + 0.0, BELIEF_DECIMALS) for x in theta]
    for x in out:
        if not (THETA_MIN <= x <= THETA_MAX):
            raise ValueError(f"belief entry {x} outside [{THETA_MIN}, {THETA_MAX}]")
    return out


def belief_text(theta: Sequence[float]) -> str:
    return "<belief>" + ", ".join(f"{x:.{BELIEF_DECIMALS}f}" for x in round_belief(theta)) + "</belief>"


def parse_belief(text: str) -> List[float]:
    """The belief tag at the START of a (stripped) assistant output -> 8 floats; ValueError if malformed."""
    m = BELIEF_RE.match(text.strip())
    if not m:
        raise ValueError(f"no leading <belief> tag: {text[:80]!r}")
    body = m.group(1).strip()
    parts = [p.strip() for p in body.split(",")]
    if len(parts) != N_ATTR or not all(re.fullmatch(_NUM, p) for p in parts):
        raise ValueError(f"malformed belief body: {body!r}")
    vals = [float(p) for p in parts]
    if any(not (THETA_MIN <= v <= THETA_MAX) for v in vals):
        raise ValueError(f"belief outside [{THETA_MIN}, {THETA_MAX}]: {body!r}")
    return vals


# ---------------------------------------------------------------------------
# scores
# ---------------------------------------------------------------------------
def scores_from_belief(belief: Sequence[float], unseen_scores: Sequence[Sequence[float]]) -> List[float]:
    """score(movie) = written belief . attribute row, rounded to SCORE_DECIMALS (exactly what the model must write)."""
    b = round_belief(belief)
    out = []
    for row in unseen_scores:
        if len(row) != N_ATTR:
            raise ValueError("attribute row length")
        out.append(round(sum(float(bk) * float(xk) for bk, xk in zip(b, row)) + 1e-12, SCORE_DECIMALS))
    return out


def scores_text(titles: Sequence[str], scores: Sequence[float]) -> str:
    if len(titles) != N_UNSEEN or len(scores) != N_UNSEEN:
        raise ValueError(f"scores line needs {N_UNSEEN} titles/scores")
    items = [f"{normalize_title(t)}: {float(s):.{SCORE_DECIMALS}f}" for t, s in zip(titles, scores)]
    return "<scores>" + "; ".join(items) + "</scores>"


def parse_scores(text: str, unseen_titles: Optional[Sequence[str]] = None) -> List[Tuple[str, float]]:
    """The scores tag at the START of a (stripped) text -> [(title, score)] * 40; with ``unseen_titles`` the titles
    must match the unseen list in order.  ValueError if malformed."""
    m = SCORES_RE.match(text.strip())
    if not m:
        raise ValueError(f"no leading <scores> tag: {text[:80]!r}")
    items = [p.strip() for p in m.group(1).strip().split(";") if p.strip()]
    out = []
    for it in items:
        if ": " not in it:
            raise ValueError(f"malformed scores item: {it!r}")
        title, val = it.rsplit(": ", 1)
        if not re.fullmatch(_NUM, val.strip()):
            raise ValueError(f"malformed score value: {it!r}")
        out.append((normalize_title(title), float(val)))
    if len(out) != N_UNSEEN:
        raise ValueError(f"scores line has {len(out)} items, expected {N_UNSEEN}")
    if unseen_titles is not None:
        want = [normalize_title(t) for t in unseen_titles]
        if [t for t, _ in out] != want:
            raise ValueError("scores titles differ from the unseen list / order")
    return out


# ---------------------------------------------------------------------------
# assistant turns and the scratchpad split
# ---------------------------------------------------------------------------
def question_turn_v2(belief: Sequence[float], title_a: str, title_b: str) -> str:
    return belief_text(belief) + "\n" + question_text(title_a, title_b)


def final_turn_v2(belief: Sequence[float], unseen_titles: Sequence[str], unseen_scores: Sequence[Sequence[float]],
                  rec_title: str) -> str:
    return (belief_text(belief) + "\n" + scores_text(unseen_titles, scores_from_belief(belief, unseen_scores))
            + "\n" + recommend_text(rec_title))


def split_scratchpad(raw: str) -> Dict[str, Optional[str]]:
    """{'belief': text|None, 'scores': text|None, 'action': remaining stripped text}.  Tags are recognised only
    at the start (belief first, then scores); anything else stays in 'action' and is judged by the v1 parsers."""
    text = raw.strip()
    belief = scores = None
    m = BELIEF_RE.match(text)
    if m:
        belief = m.group(0)
        text = text[m.end():].strip()
    m = SCORES_RE.match(text)
    if m:
        scores = m.group(0)
        text = text[m.end():].strip()
    return {"belief": belief, "scores": scores, "action": text}


def build_messages_v2(prompts: Dict[str, str], public: dict, interactions: Sequence[Sequence],
                      theta_hat_by_turn: Sequence[Sequence[float]], final_idx: int, variant: str = "v2") -> List[dict]:
    """v1 transcript structure (24 messages) with the v2 assistant turns.  theta_hat_by_turn[t] = the teacher's
    belief after t answers (t = 0 is the prior) -> written before question t+1; theta_hat_by_turn[10] before the final."""
    if variant not in VARIANTS:
        raise ValueError(variant)
    if len(interactions) != QUESTION_BUDGET or len(theta_hat_by_turn) != QUESTION_BUDGET + 1:
        raise ValueError("need 10 interactions and 11 beliefs")
    if any(th is None for th in theta_hat_by_turn):
        raise ValueError("teacher has no belief (theta_hat_by_turn is null) -> no v2 dialogue")
    seen = [normalize_title(t) for t in public["seen_movies_names"]]
    unseen = [normalize_title(t) for t in public["unseen_movies_names"]]
    msgs = [{"role": "system", "content": prompts["instruction"]},
            {"role": "user", "content": config_message(public)}]
    for t, (i, j, answer) in enumerate(interactions):
        if variant == "v2":
            msgs.append({"role": "assistant", "content": question_turn_v2(theta_hat_by_turn[t], seen[int(i)], seen[int(j)])})
        else:
            msgs.append({"role": "assistant", "content": question_text(seen[int(i)], seen[int(j)])})
        msgs.append({"role": "user", "content": answer_text(answer)})
    msgs.append({"role": "user", "content": prompts["last_turn"]})
    msgs.append({"role": "assistant", "content": final_turn_v2(theta_hat_by_turn[QUESTION_BUDGET], unseen,
                                                                public["unseen_movies_attribute_scores"], unseen[int(final_idx)])})
    return msgs


def final_is_consistent(final_turn: str, unseen_titles: Sequence[str]) -> bool:
    """recommend == argmax of the written scores (ties: any tied maximum counts)."""
    sp = split_scratchpad(final_turn)
    if sp["scores"] is None:
        return False
    sc = parse_scores(sp["scores"], unseen_titles)
    rec = parse_recommendation(sp["action"])
    best = max(s for _, s in sc)
    return rec in {t for t, s in sc if s == best}


def attributes_in_order() -> List[str]:
    return list(ATTRIBUTES)
