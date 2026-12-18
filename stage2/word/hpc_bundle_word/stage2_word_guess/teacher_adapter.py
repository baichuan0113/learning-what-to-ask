"""D3: the three Stage-1 teachers behind one rollout that exposes the belief per turn (plan revision 2, hard rule 4).

The loop mirrors ``stage1_word_guess/run_eval.py::run_episode`` call for call (same environment, feedback matrix,
RandomState(10000 * episode_id + seed), select_action and belief.update order), so the guess sequences replay the
Stage-1 official-400 results bit-exactly (verified by stage1_regression.py).  Nothing here draws from a global RNG.
Per turn the trace additionally records the exact consistent set before the guess (the <candidates> scratchpad of D5),
the ELBO support (q >= 1e-3) and whether it equals the exact set, and exact-EIG diagnostics of the chosen guess under
the shadow exact posterior (optimality, regret).
"""

from __future__ import annotations

import time
from typing import List, Optional

import numpy as np

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from common import ELBO_SUPPORT_THRESHOLD, MAX_TURNS, TEACHERS  # noqa: E402
from beliefs import ELBO_LR_DEFAULT, ELBO_STEPS_DEFAULT, CategoricalELBOBelief, ExactBayesBelief, entropy_nats  # noqa: E402
from eig import eig_exact  # noqa: E402
from env import WordGuessEnv  # noqa: E402
from feedback import ALL_GREEN_CODE, feedback_matrix  # noqa: E402
from policies import COMMIT_THRESHOLD, select_action  # noqa: E402
from sft_format import feedback_text  # noqa: E402

TEACHER_CONFIG = {"max_turns": MAX_TURNS, "beta": 1.0, "epsilon": 1e-6, "elbo_steps": ELBO_STEPS_DEFAULT, "elbo_lr": ELBO_LR_DEFAULT,
                  "commit_threshold": COMMIT_THRESHOLD}          # == stage1 run_eval DEFAULTS (frozen Stage-1 settings)
EXACT_EIG_TOL = 1e-9
TRACE_SCHEMA = "word_guess_master_trace_v1"


def rollout(vocab, secret_word: str, method: str, episode_id_int: int, seed: int = 0, cfg: Optional[dict] = None,
            record_probs: bool = False) -> dict:
    """One teacher episode.  Returns the master-trace body (no bank metadata); the secret is used by the environment only."""
    if method not in TEACHERS:
        raise ValueError(method)
    cfg = dict(TEACHER_CONFIG if cfg is None else cfg)
    t0 = time.time()
    vocab = tuple(vocab)
    env = WordGuessEnv(vocab, secret_word, cfg["max_turns"])
    fb = feedback_matrix(vocab)
    rng = np.random.RandomState(10_000 * int(episode_id_int) + int(seed))
    if method == "exact_eig":
        belief = ExactBayesBelief(fb)
    else:
        belief = CategoricalELBOBelief(fb, steps=cfg["elbo_steps"], lr=cfg["elbo_lr"], beta=cfg["beta"], eps=cfg["epsilon"])
    shadow = ExactBayesBelief(fb)
    used = np.zeros(len(vocab), dtype=bool)
    turns: List[dict] = []
    solved, attempts = False, cfg["max_turns"]
    n_support_mismatch = 0
    for t in range(1, cfg["max_turns"] + 1):
        probs = belief.probs
        exact_probs = shadow.probs
        exact_set = [int(k) for k in np.flatnonzero(exact_probs > 0)]
        if method == "exact_eig":
            elbo_support = None
            support_eq = None
        else:
            elbo_support = [int(k) for k in np.flatnonzero(probs >= ELBO_SUPPORT_THRESHOLD)]
            support_eq = bool(elbo_support == exact_set)
            n_support_mismatch += int(not support_eq)
        sel = select_action(method, probs, used, fb, rng=rng, eps=cfg["epsilon"], commit_threshold=cfg["commit_threshold"])
        a = int(sel["action_idx"])
        assert not used[a] and 0 <= a < len(vocab)
        legal = np.flatnonzero(~used)
        ex = eig_exact(exact_probs, fb, legal)                  # exact-EIG diagnostics under the shadow posterior
        ex_max = float(ex.max())
        ex_chosen = float(ex[list(legal).index(a)])
        step = env.step(vocab[a])
        used[a] = True
        rec = {"turn": t, "guess": vocab[a], "action_idx": a, "feedback": [int(y) for y in step.feedback], "feedback_code": int(step.code),
               "feedback_text": feedback_text(step.feedback),
               "candidates_before": exact_set, "n_candidates_before": len(exact_set),
               "elbo_support_before": elbo_support, "elbo_support_equals_exact": support_eq,
               "q_secret_before": float(probs[env.secret_idx]), "belief_entropy_before": entropy_nats(probs),
               "max_posterior_before": float(sel["max_posterior"]), "commit": bool(sel["commit"]),
               "commit_fallback": bool(sel["commit_fallback"]), "selected_eig": sel["selected_eig"], "n_eig_tied": sel["n_tied"],
               "n_legal": int(sel["n_legal"]), "exact_eig_max": ex_max, "exact_eig_chosen": ex_chosen,
               "exact_eig_optimal": bool(ex_chosen >= ex_max - EXACT_EIG_TOL), "exact_eig_regret": float(max(0.0, ex_max - ex_chosen)),
               "guess_in_candidates": bool(a in exact_set)}
        if record_probs:
            rec["probs_before"] = [round(float(x), 8) for x in probs]
        turns.append(rec)
        if step.code == ALL_GREEN_CODE:
            solved, attempts = True, t
            break
        belief.update(a, step.code)
        shadow.update(a, step.code)
        turns[-1]["n_candidates_after"] = shadow.n_consistent
        if method != "exact_eig":
            turns[-1]["kl_to_analytic_after"] = belief.last_kl_to_analytic
    assert env.solved == solved
    return {"schema_version": TRACE_SCHEMA, "teacher": method, "seed": int(seed), "rng_seed": 10_000 * int(episode_id_int) + int(seed),
            "solved": bool(solved), "attempts": int(attempts), "max_turns": cfg["max_turns"], "first_guess": turns[0]["guess"],
            "final_guess": turns[-1]["guess"], "commit_turn": next((x["turn"] for x in turns if x["commit"]), None),
            "n_elbo_support_mismatch": n_support_mismatch, "teacher_config": cfg, "wall_time_s": time.time() - t0, "turns": turns}


def guess_sequence(trace: dict) -> List[str]:
    return [t["guess"] for t in trace["turns"]]
