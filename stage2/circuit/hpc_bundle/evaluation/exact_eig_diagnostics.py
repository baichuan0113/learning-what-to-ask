"""Exact-EIG diagnostics for LLM query trajectories (plan sections 12-14).

Evaluator-only: the exact posterior over H_valid is reconstructed from the
observed (action, answer) history and NEVER fed to the model.  Reuses the
Stage-1 ``ExactBayes`` implementation (circuit_validation.py, frozen v1).
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)

from circuit_hypotheses import N_ACTIONS  # noqa: E402
from circuit_validation import TIE_TOL, ExactBayes  # noqa: E402


class EIGTracker:
    """Shadow exact posterior on the model's own history + per-turn EIG scores."""

    def __init__(self, pred: np.ndarray):
        self.bayes = ExactBayes(pred)
        self.asked: List[int] = []

    @property
    def unqueried(self) -> np.ndarray:
        return np.array([a for a in range(N_ACTIONS) if a not in self.asked], dtype=int)

    @property
    def version_space_size(self) -> int:
        return int((self.bayes.w > 0).sum())

    def score_turn(self, action_id: Optional[int], valid: bool, repeated: bool) -> Dict[str, object]:
        """Exact EIG of every unqueried legal action at the current history,
        the model's selected EIG, regret and tied-optimality (plan sections 12-13).
        Must be called BEFORE ``observe`` for that turn."""
        avail = self.unqueried
        eig = self.bayes.eig_bits(avail) if len(avail) else np.zeros(0)
        max_eig = float(eig.max()) if len(eig) else 0.0
        tied = [int(a) for a, e in zip(avail, eig) if e >= max_eig - TIE_TOL] if len(eig) else []
        useful = valid and not repeated
        if useful:
            k = int(np.flatnonzero(avail == action_id)[0])
            selected = float(eig[k])
            optimal = bool(selected >= max_eig - TIE_TOL)
        else:                                   # invalid or repeated: wasted turn
            selected, optimal = 0.0, False
        return {"exact_selected_eig": selected, "exact_max_eig": max_eig,
                "eig_regret": max(0.0, max_eig - selected), "eig_optimal": optimal,
                "n_tied_optimal_actions": len(tied), "tied_optimal_actions": tied,
                "n_unqueried": int(len(avail)), "version_space_before": self.version_space_size}

    def observe(self, action_id: int, answer: int) -> None:
        assert action_id not in self.asked
        self.bayes.observe(int(action_id), int(answer))
        self.asked.append(int(action_id))
