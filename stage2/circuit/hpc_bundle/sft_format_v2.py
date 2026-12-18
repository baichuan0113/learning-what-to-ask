"""v2 (belief-scratchpad) Circuit Decoding chat format = the frozen v1 format (sft_format.py, untouched) plus a
belief line before every action:

  query turn : <belief>b1, ..., b24</belief>\n<query>C(x0,x1,x2)</query>
  final turn : <belief>b1, ..., b24</belief>\n<guess>24 bits</guess>

b_k is the TEACHER's per-bit marginal after the answers so far, b_k = sum_j q_t(theta_j) * pred[j, k] (two decimals,
final-answer bit order: A on inputs 000..111, then B, then C), recomputed deterministically from the recorded
(action, answer) prefix by belief_replay.py.  One parser (split_scratchpad) serves the SFT validator, the training
smoke test and the v2 evaluator; the action after the scratchpad is parsed by the frozen v1 parsers.
"""

from __future__ import annotations

import os
import re
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from circuit_hypotheses import N_ACTIONS  # noqa: E402
from sft_format import (action_to_query_text, answer_text, config_message, guess_text, load_prompts,  # noqa: E402
                        parse_guess)

PROMPT_DIR_V2 = os.path.join(HERE, "prompts_v2")
INSTRUCTION_PATH_V2 = os.path.join(PROMPT_DIR_V2, "circuit_decoding_instruction.txt")
LAST_TURN_PATH_V2 = os.path.join(PROMPT_DIR_V2, "circuit_decoding_last_turn_prompt.txt")

SFT_SCHEMA_VERSION_V2 = "circuit_sft_v2"
COMPILER_VERSION_V2 = "compile_sft_dataset_v2"
BELIEF_DECIMALS = 2
BELIEF_SOURCE = "teacher_posterior_marginals_replayed"
N_BELIEF = N_ACTIONS                       # 24 per-bit marginals
BELIEF_RE = re.compile(r"^<belief>(.*?)</belief>", re.DOTALL)
_NUM = r"[01]\.[0-9]{2}"
UNDETERMINED_TOL = 0.005                   # a written 0.50 does not constrain the guess bit


def load_prompts_v2() -> Dict[str, str]:
    p = load_prompts(INSTRUCTION_PATH_V2, LAST_TURN_PATH_V2)       # template hash != v1 (different texts)
    p["protocol"] = "v2"
    return p


# ---------------------------------------------------------------------------
# belief line
# ---------------------------------------------------------------------------
def round_belief(marginals: Sequence[float]) -> List[float]:
    m = [float(x) for x in marginals]
    if len(m) != N_BELIEF:
        raise ValueError(f"belief must have {N_BELIEF} entries, got {len(m)}")
    out = []
    for x in m:
        if not (-1e-9 <= x <= 1 + 1e-9):
            raise ValueError(f"marginal {x} outside [0, 1]")
        out.append(round(min(1.0, max(0.0, x)) + 1e-12, BELIEF_DECIMALS))
    return out


def belief_text(marginals: Sequence[float]) -> str:
    return "<belief>" + ", ".join(f"{x:.{BELIEF_DECIMALS}f}" for x in round_belief(marginals)) + "</belief>"


def parse_belief(text: str) -> List[float]:
    """The belief tag at the START of a (stripped) assistant output -> 24 floats in [0, 1]; ValueError if malformed."""
    m = BELIEF_RE.match(text.strip())
    if not m:
        raise ValueError(f"no leading <belief> tag: {text[:80]!r}")
    parts = [p.strip() for p in m.group(1).strip().split(",")]
    if len(parts) != N_BELIEF or not all(re.fullmatch(_NUM, p) for p in parts):
        raise ValueError(f"malformed belief body: {m.group(1)[:80]!r}")
    vals = [float(p) for p in parts]
    if any(not (0.0 <= v <= 1.0) for v in vals):
        raise ValueError("belief entry outside [0, 1]")
    return vals


def split_scratchpad(raw: str) -> Dict[str, Optional[object]]:
    """{'belief': tag text|None, 'belief_values': [24 floats]|None, 'action': remaining stripped text}.
    The tag is recognised only at the start; anything else stays in 'action' and is judged by the v1 parsers."""
    text = raw.strip()
    belief = values = None
    m = BELIEF_RE.match(text)
    if m:
        belief = m.group(0)
        try:
            values = parse_belief(belief)
        except ValueError:
            values = None
        text = text[m.end():].strip()
    return {"belief": belief, "belief_values": values, "action": text}


def guess_belief_consistency(belief_values: Optional[Sequence[float]], guess: Optional[str]) -> dict:
    """guess bit k must equal [b_k > 0.5] wherever |b_k - 0.5| > UNDETERMINED_TOL (a written 0.50 is unconstrained)."""
    if belief_values is None or guess is None or len(guess) != N_BELIEF:
        return {"consistent": False, "n_disagree": None, "n_undetermined": None, "evaluable": False}
    n_dis = n_und = 0
    for b, g in zip(belief_values, guess):
        if abs(b - 0.5) <= UNDETERMINED_TOL:
            n_und += 1
        elif int(g) != int(b > 0.5):
            n_dis += 1
    return {"consistent": n_dis == 0, "n_disagree": n_dis, "n_undetermined": n_und, "evaluable": True}


# ---------------------------------------------------------------------------
# assistant turns and the transcript
# ---------------------------------------------------------------------------
def query_turn_v2(marginals: Sequence[float], action_id: int) -> str:
    return belief_text(marginals) + "\n" + action_to_query_text(int(action_id))


def final_turn_v2(marginals: Sequence[float], final_guess: str) -> str:
    return belief_text(marginals) + "\n" + guess_text(final_guess)


def build_messages_v2(prompts: Dict[str, str], components: Dict[str, int], interactions: Sequence[Sequence[int]],
                      beliefs: Sequence[Sequence[float]], final_guess: str) -> List[dict]:
    """v1 transcript structure (40 messages) with the v2 assistant turns.  beliefs[t] = the teacher's marginals after t
    answers (t = 0 is the uniform prior) -> written before query t+1; beliefs[18] before the final guess."""
    b = len(interactions)
    if b != 18 or len(beliefs) != b + 1:
        raise ValueError(f"need 18 interactions and 19 beliefs, got {b} / {len(beliefs)}")
    msgs = [{"role": "system", "content": prompts["instruction"]},
            {"role": "user", "content": config_message(3, 3, components)}]
    for t, (a, y) in enumerate(interactions):
        msgs.append({"role": "assistant", "content": query_turn_v2(beliefs[t], int(a))})
        msgs.append({"role": "user", "content": answer_text(int(y))})
    msgs.append({"role": "user", "content": prompts["last_turn"]})
    msgs.append({"role": "assistant", "content": final_turn_v2(beliefs[b], final_guess)})
    return msgs


def final_is_consistent(final_turn: str) -> dict:
    sp = split_scratchpad(final_turn)
    try:
        guess = parse_guess(sp["action"])
    except ValueError:
        guess = None
    return guess_belief_consistency(sp["belief_values"], guess)


def marginals_from_posterior(probs: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """24 per-bit marginals sum_k q(theta_k) * pred[k, :] (pred is the uint8 (K, 24) prediction matrix)."""
    return np.asarray(probs, dtype=np.float64) @ np.asarray(pred, dtype=np.float64)
