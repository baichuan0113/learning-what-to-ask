"""Expected information gain over feedback partitions (plan section 12), vectorised over candidate actions.

EIG_t(a) = H[p_t(y | a)] - sum_k q_t(k) H[p(y | k, a)]  (nats).
  exact Bayes : p(y | k, a) = 1{f(a, w_k) = y}  -> conditional entropy 0, EIG = entropy of the posterior mass partition
  ELBO        : p_eps(y | k, a)                   -> conditional entropy H_eps (constant), full expression implemented
Tie-break (deterministic): highest EIG; among ties (tol 1e-12) the largest current posterior q(a); then the earliest
vocabulary index.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

from feedback import N_PATTERNS

TIE_TOL = 1e-12            # exact Bayes: EIG values are exact partition entropies
# ELBO: the eps-smoothing and the residual refuted mass (~1e-5) perturb the EIG of exactly-tied actions by <= 7e-5 (measured on
# the official vocabularies), while genuinely different partition entropies differ by >= 2.8e-4; 1e-4 therefore restores the
# plan's tie-break (prefer the likely answer among equally informative guesses) without changing any genuine EIG ordering.
TIE_TOL_ELBO = 1e-4


def partition_mass(q: np.ndarray, fb_matrix: np.ndarray, actions: Sequence[int]) -> np.ndarray:
    """mass[i, y] = sum_k q(k) 1{f(actions[i], w_k) = y}   -> (len(actions), 243)."""
    q = np.asarray(q, dtype=np.float64)
    acts = np.asarray(actions, dtype=np.int64)
    codes = np.asarray(fb_matrix)[acts, :]                                        # (A, K)
    mass = np.zeros((len(acts), N_PATTERNS), dtype=np.float64)
    rows = np.repeat(np.arange(len(acts)), codes.shape[1])
    np.add.at(mass, (rows, codes.ravel()), np.tile(q, len(acts)))
    return mass


def _entropy_rows(p: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0)
    return -t.sum(axis=1)


def eig_exact(q: np.ndarray, fb_matrix: np.ndarray, actions: Sequence[int]) -> np.ndarray:
    """Deterministic feedback: EIG(a) = H[p_t(y | a)]."""
    return _entropy_rows(partition_mass(q, fb_matrix, actions))


def conditional_entropy_eps(eps: float) -> float:
    e = float(eps)
    return float(-(1.0 - e) * np.log(1.0 - e) - e * np.log(e / (N_PATTERNS - 1)))


def eig_elbo(q: np.ndarray, fb_matrix: np.ndarray, actions: Sequence[int], eps: float) -> np.ndarray:
    """Smoothed likelihood: p_t(y | a) = (1 - eps) mass[y] + eps/242 (1 - mass[y]); EIG = H[p_t] - H_eps."""
    mass = partition_mass(q, fb_matrix, actions)
    e = float(eps)
    pred = (1.0 - e) * mass + (e / (N_PATTERNS - 1)) * (1.0 - mass)
    return _entropy_rows(pred) - conditional_entropy_eps(e)


def select_with_tiebreak(scores: np.ndarray, q: np.ndarray, actions: Sequence[int], tol: float = TIE_TOL) -> Tuple[int, int]:
    """Returns (chosen action index, number of EIG-tied candidates)."""
    scores = np.asarray(scores, dtype=np.float64)
    acts = np.asarray(actions, dtype=np.int64)
    top = np.flatnonzero(scores >= scores.max() - tol)
    if len(top) == 1:
        return int(acts[top[0]]), 1
    qa = np.asarray(q, dtype=np.float64)[acts[top]]
    best_q = np.flatnonzero(qa >= qa.max() - tol)
    cand = acts[top[best_q]]
    return int(cand.min()), int(len(top))
