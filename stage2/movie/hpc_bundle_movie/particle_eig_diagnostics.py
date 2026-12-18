"""Reference-posterior EIG diagnostics (plan section 13).

The reference belief is the Stage-1 particle posterior: N grid particles theta_k ~ U({0.0..0.9}^8)
(numpy RandomState(seed)), exact Bayes with the tau-aware Bradley-Terry likelihood
p(A > B | theta) = sigmoid((u_A - u_B) / tau), Yes/No answers applied as updates, "No Preference"
ignored.  For any trajectory (teacher or student) it yields, per question, the BALD-EIG (nats) of every
legal pair, the EIG of the chosen pair, whether it was optimal (ties counted), the regret, and per turn
the posterior mass on particles whose best unseen movie is a true optimum ("identified").
Computed in the RAW attribute space (utility differences are the same as in the standardised space).
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from movie_task import ALL_PAIRS, GRID, N_ATTR, N_SEEN  # noqa: E402

DEFAULT_PARTICLES = 200_000
DEFAULT_SEED = 0
DEFAULT_TAU = 0.1
TIE_TOL = 1e-6           # EIG ties (float32 arithmetic)
_EPS64 = 1e-12
_EPS32 = 1e-7            # float32 resolution: 1 - 1e-7 is still < 1


def _h(p: np.ndarray) -> np.ndarray:
    eps = _EPS32 if p.dtype == np.float32 else _EPS64
    p = np.clip(p, eps, 1.0 - eps)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


class ReferencePosterior:
    """Built once per episode (the expensive (190, N) tables); ``reset()`` returns it to the prior so the same
    object serves every teacher / student trajectory of that episode."""

    def __init__(self, seen_scores: Sequence[Sequence[float]], unseen_scores: Sequence[Sequence[float]],
                 n_particles: int = DEFAULT_PARTICLES, seed: int = DEFAULT_SEED, tau: float = DEFAULT_TAU):
        rng = np.random.RandomState(seed)
        theta = np.asarray(GRID, dtype=np.float32)[rng.randint(0, len(GRID), size=(n_particles, N_ATTR))]
        seen = np.asarray(seen_scores, dtype=np.float32)
        unseen = np.asarray(unseen_scores, dtype=np.float32)
        self.tau = float(tau)
        self.n = int(n_particles)
        self.seed = int(seed)
        self.u_seen = seen @ theta.T                                   # (20, N)
        self.best_unseen = np.argmax(unseen @ theta.T, axis=0)         # (N,) each particle's best unseen movie
        pairs = np.asarray(ALL_PAIRS)
        diff = (seen[pairs[:, 0]] - seen[pairs[:, 1]]) / np.float32(self.tau)   # (190, 8)
        d = diff @ theta.T                                             # (190, N) logits, one BLAS call
        self.p = 1.0 / (1.0 + np.exp(-d, dtype=np.float32))           # P(Yes | particle) for every legal pair
        self.hp = _h(self.p)                                           # float32
        self.reset()

    def reset(self) -> None:
        self.log_w = np.zeros(self.n, dtype=np.float64)

    @property
    def w(self) -> np.ndarray:
        m = self.log_w.max()
        w = np.exp(self.log_w - m)
        return w / w.sum()

    def eig_all_pairs(self) -> np.ndarray:
        w = self.w.astype(np.float32)
        marg = (self.p @ w).astype(np.float64)             # (190,)
        return _h(marg) - (self.hp @ w).astype(np.float64)

    def update(self, i: int, j: int, answer: str) -> None:
        if answer not in ("Yes", "No"):
            return                                         # No Preference / invalid: no information
        logit = ((self.u_seen[int(i)] - self.u_seen[int(j)]) / self.tau).astype(np.float64)
        s = logit if answer == "Yes" else -logit
        self.log_w += -np.logaddexp(0.0, -s)               # log sigmoid(s)

    def p_best(self, best_set: Sequence[int]) -> float:
        mask = np.isin(self.best_unseen, np.asarray(list(best_set)))
        return float(self.w[mask].sum())


def diagnose(seen_scores, unseen_scores, interactions: Sequence[Sequence], best_set: Sequence[int],
             n_particles: int = DEFAULT_PARTICLES, seed: int = DEFAULT_SEED, tau: float = DEFAULT_TAU,
             ref: Optional[ReferencePosterior] = None) -> Dict[str, list]:
    """interactions: [[i, j, answer], ...] (i/j may be None for invalid questions).  Returns per-question
    and per-turn lists (turn 0 = prior).  Pass a prebuilt ``ref`` (same episode) to share the tables."""
    if ref is None:
        ref = ReferencePosterior(seen_scores, unseen_scores, n_particles, seed, tau)
    else:
        ref.reset()
        n_particles, seed, tau = ref.n, ref.seed, ref.tau
    out = {"ref_eig_chosen_nats_by_query": [], "ref_eig_max_nats_by_query": [], "ref_eig_regret_nats_by_query": [],
           "ref_eig_optimal_by_query": [], "ref_n_tied_optimal_by_query": [], "ref_p_best_by_turn": [ref.p_best(best_set)]}
    for it in interactions:
        i, j, answer = it[0], it[1], it[2]
        eig = ref.eig_all_pairs()
        emax = float(eig.max())
        n_tied = int(np.sum(eig >= emax - TIE_TOL))
        if i is None or j is None or i == j:
            chosen = 0.0
        else:
            a, b = (i, j) if i < j else (j, i)
            chosen = float(eig[ALL_PAIRS.index((int(a), int(b)))])
        out["ref_eig_chosen_nats_by_query"].append(chosen)
        out["ref_eig_max_nats_by_query"].append(emax)
        out["ref_eig_regret_nats_by_query"].append(max(emax - chosen, 0.0))
        out["ref_eig_optimal_by_query"].append(bool(chosen >= emax - TIE_TOL))
        out["ref_n_tied_optimal_by_query"].append(n_tied)
        if i is not None and j is not None:
            ref.update(i, j, answer)
        out["ref_p_best_by_turn"].append(ref.p_best(best_set))
    out["ref_config"] = {"n_particles": n_particles, "seed": seed, "tau": tau, "tie_tol": TIE_TOL}
    return out
