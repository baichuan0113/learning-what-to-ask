"""Protocol ``v2`` (belief scratchpad) for the circuit evaluator: a leading <belief>...</belief> block is split off as a
diagnostic and the remaining text is judged by the FROZEN v1 parsers (interactive_environment.classify_query /
score_final).  The belief is never scored; a malformed or missing belief does not by itself invalidate a turn.
The transcript shown to the model on later turns is its own stripped raw output (belief + action), as in training."""

from __future__ import annotations

import os
import sys
from typing import Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.abspath(os.path.join(HERE, ".."))
BUNDLE = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (BUNDLE, EVAL_DIR, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from interactive_environment import classify_query, score_final  # noqa: E402  (frozen v1)
from sft_format_v2 import guess_belief_consistency, split_scratchpad  # noqa: E402

V2_VERSION = "circuit_v2_protocol_v1"
BUDGETS = {"query_max_new_tokens": 224, "final_max_new_tokens": 256}


def protocol_doc() -> dict:
    return {"version": V2_VERSION, "prompt": "prompts_v2 (rule 5: <belief>24 marginals</belief> before every query; final: belief then guess)",
            "rule": "a leading well-formed <belief>...</belief> block is split off (diagnostic only); the remainder is judged by the frozen "
                    "v1 strict parsers; a malformed/missing belief does not invalidate the turn; invalid = turn consumed; repeats as frozen",
            "budgets": dict(BUDGETS),
            "diagnostics": "per turn: belief_ok, belief_values (24 floats), belief_mae_exact (mean |written - exact posterior marginal|); "
                           "final: final_belief_ok, final_belief_values, final_belief_mae_exact, guess_consistent_with_belief",
            "transcript": "the model's own stripped raw output (belief + action) as the assistant turn, feedback as the user turn"}


def belief_fields(sp: dict, exact_marginals: Optional[np.ndarray], prefix: str = "") -> dict:
    vals = sp["belief_values"]
    mae = None
    if vals is not None and exact_marginals is not None:
        mae = float(np.mean(np.abs(np.asarray(vals, dtype=float) - np.asarray(exact_marginals, dtype=float))))
    return {f"{prefix}belief_ok": vals is not None, f"{prefix}belief_present": sp["belief"] is not None,
            f"{prefix}belief_values": vals, f"{prefix}belief_mae_exact": mae}


def classify_query_v2(raw_output: str, asked: dict, exact_marginals: Optional[np.ndarray] = None) -> dict:
    sp = split_scratchpad(raw_output)
    cls = classify_query(sp["action"], asked)
    cls.update(belief_fields(sp, exact_marginals))
    return cls


def score_final_v2(raw_final_output: str, theta_star, exact_marginals: Optional[np.ndarray] = None) -> dict:
    sp = split_scratchpad(raw_final_output)
    fin = score_final(sp["action"], theta_star)
    fin.update(belief_fields(sp, exact_marginals, prefix="final_"))
    cons = guess_belief_consistency(sp["belief_values"], fin["parsed_final_guess"])
    fin["guess_consistent_with_belief"] = bool(cons["consistent"]) if cons["evaluable"] else None
    fin["guess_belief_n_disagree"] = cons["n_disagree"]
    fin["guess_belief_n_undetermined"] = cons["n_undetermined"]
    return fin
