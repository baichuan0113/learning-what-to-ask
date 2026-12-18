"""The Stage-2 simulated user / environment (plan section 11), shared by teacher
rollouts (index-based API) and the student evaluation (title-based API).

user_model = "deterministic" (D1, paper protocol): Yes iff score(A) > score(B), No iff <,
             No Preference iff |diff| <= no_preference_eps (default 0.0 = exact ties only).
user_model = "bradley_terry": the Stage-1 user (run_experiment.SimUser, tau, seeded torch generator);
             answers Yes iff the user picks A.  Kept for the Stage-1 regression check only.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from movie_task import (ANSWERS, INVALID_FEEDBACK, N_SEEN, N_UNSEEN, QUESTION_BUDGET, answer_for_pair,  # noqa: E402
                        normalize_title, score_recommendation)

USER_MODELS = ("deterministic", "bradley_terry")


class MovieEnvironment:
    def __init__(self, ep: dict, user_model: str = "deterministic", tau: float = 0.1, seed: int = 0,
                 no_preference_eps: float = 0.0, budget: int = QUESTION_BUDGET, sim_user=None):
        assert user_model in USER_MODELS, user_model
        self.ep = ep
        self.user_model = user_model
        self.tau = float(tau)
        self.eps = float(no_preference_eps)
        self.budget = int(budget)
        self.u_seen = np.asarray(ep["u_seen"], dtype=np.float64)
        self.u_unseen = np.asarray(ep["u_unseen"], dtype=np.float64)
        pub = ep["public"]
        self.seen_titles = [normalize_title(t) for t in pub["seen_movies_names"]]
        self.unseen_titles = [normalize_title(t) for t in pub["unseen_movies_names"]]
        self._seen_index = {t: k for k, t in enumerate(self.seen_titles)}
        self._unseen_index = {t: k for k, t in enumerate(self.unseen_titles)}
        self.sim_user = sim_user
        if user_model == "bradley_terry" and sim_user is None:
            import run_experiment as rex
            self.sim_user = rex.SimUser(ep["u_true_seen"].clone(), temperature=self.tau, seed=seed)
        self.reset()

    # -------------------------------------------------------------- state
    def reset(self) -> None:
        self.history: List[dict] = []
        self.asked_pairs: set = set()
        self.final: Optional[dict] = None

    @property
    def turns_used(self) -> int:
        return len(self.history)

    @property
    def budget_exhausted(self) -> bool:
        return self.turns_used >= self.budget

    # -------------------------------------------------------------- answers
    def answer_idx(self, i: int, j: int) -> str:
        """The user's answer to 'Would you prefer watching seen[i] over seen[j]?'."""
        if self.user_model == "deterministic":
            return answer_for_pair(self.u_seen[i], self.u_seen[j], self.eps)
        c = self.sim_user.choose_pair(int(i), int(j))
        return "Yes" if c == i else "No"

    def ask_idx(self, i: int, j: int) -> dict:
        assert not self.budget_exhausted, "question budget exhausted"
        i, j = int(i), int(j)
        valid = 0 <= i < N_SEEN and 0 <= j < N_SEEN and i != j
        pair = (min(i, j), max(i, j)) if valid else None
        repeated = bool(valid and pair in self.asked_pairs)
        if valid:
            answer = self.answer_idx(i, j)
            self.asked_pairs.add(pair)
            rec = {"turn": self.turns_used + 1, "i": i, "j": j, "valid": True, "repeated": repeated,
                   "answer": answer, "feedback": answer,
                   "u_i": float(self.u_seen[i]), "u_j": float(self.u_seen[j])}
        else:
            rec = {"turn": self.turns_used + 1, "i": i, "j": j, "valid": False, "repeated": False,
                   "answer": None, "feedback": INVALID_FEEDBACK, "u_i": None, "u_j": None}
        self.history.append(rec)
        return rec

    def ask_titles(self, a: Optional[str], b: Optional[str]) -> dict:
        """Title-based question (student evaluation).  Unknown / non-seen / identical titles are invalid."""
        assert not self.budget_exhausted, "question budget exhausted"
        ia = self._seen_index.get(normalize_title(a)) if a is not None else None
        ib = self._seen_index.get(normalize_title(b)) if b is not None else None
        if ia is None or ib is None or ia == ib:
            rec = {"turn": self.turns_used + 1, "i": ia, "j": ib, "valid": False, "repeated": False,
                   "answer": None, "feedback": INVALID_FEEDBACK, "u_i": None, "u_j": None,
                   "title_a": a, "title_b": b}
            self.history.append(rec)
            return rec
        rec = self.ask_idx(ia, ib)
        rec["title_a"], rec["title_b"] = self.seen_titles[ia], self.seen_titles[ib]
        return rec

    # -------------------------------------------------------------- final
    def recommend_idx(self, k: Optional[int]) -> dict:
        idx = None if k is None or not (0 <= int(k) < N_UNSEEN) else int(k)
        res = score_recommendation(self.u_unseen, idx)
        res.update({"rec_idx": idx, "rec_title": self.unseen_titles[idx] if idx is not None else None,
                    "final_parse_success": idx is not None})
        self.final = res
        return res

    def recommend_title(self, title: Optional[str]) -> dict:
        idx = self._unseen_index.get(normalize_title(title)) if title is not None else None
        res = self.recommend_idx(idx)
        res["raw_title"] = title
        return res

    # -------------------------------------------------------------- summaries
    def rates(self) -> Dict[str, float]:
        n = max(len(self.history), 1)
        return {"valid_question_rate": sum(h["valid"] for h in self.history) / n,
                "repeated_question_rate": sum(h["repeated"] for h in self.history) / n,
                "no_preference_rate": sum(h["answer"] == "No Preference" for h in self.history) / n,
                "distinct_pairs": len(self.asked_pairs)}
