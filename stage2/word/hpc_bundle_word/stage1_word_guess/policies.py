"""Action selection (plan sections 12-13): EIG (exact or ELBO likelihood) or uniform random over UNGUESSED words,
with the common commit rule (max posterior >= 0.999 -> guess the MAP word).  The functions receive the belief,
the used-mask and the vocabulary's feedback matrix -- never the secret, the row or the environment."""

from __future__ import annotations

from typing import Optional

import numpy as np

from eig import TIE_TOL, TIE_TOL_ELBO, eig_elbo, eig_exact, select_with_tiebreak

COMMIT_THRESHOLD = 0.999
METHODS = ("elbo_eig", "elbo_random", "exact_eig")


def select_action(method: str, probs: np.ndarray, used: np.ndarray, fb_matrix: np.ndarray,
                  rng: Optional[np.random.RandomState] = None, eps: float = 1e-6,
                  commit_threshold: float = COMMIT_THRESHOLD) -> dict:
    """probs: current belief over the vocabulary; used: bool mask of guessed words.  Returns
    {action_idx, commit, commit_fallback, selected_eig, max_posterior, map_idx, n_tied, n_legal}."""
    probs = np.asarray(probs, dtype=np.float64)
    used = np.asarray(used, dtype=bool)
    legal = np.flatnonzero(~used)
    if len(legal) == 0:
        raise RuntimeError("no legal action left")
    map_idx = int(np.argmax(probs))
    max_post = float(probs[map_idx])
    out = {"commit": False, "commit_fallback": False, "selected_eig": None, "max_posterior": max_post,
           "map_idx": map_idx, "n_tied": None, "n_legal": int(len(legal))}
    if max_post >= commit_threshold:
        if not used[map_idx]:
            out.update(action_idx=map_idx, commit=True)
            return out
        out["commit_fallback"] = True                       # MAP already guessed (cannot happen for exact Bayes)
    if method == "elbo_random":
        if rng is None:
            raise ValueError("elbo_random needs an rng")
        out.update(action_idx=int(legal[rng.randint(len(legal))]))
        return out
    if method == "exact_eig":
        scores, tol = eig_exact(probs, fb_matrix, legal), TIE_TOL
    elif method == "elbo_eig":
        scores, tol = eig_elbo(probs, fb_matrix, legal, eps), TIE_TOL_ELBO
    else:
        raise ValueError(method)
    a, n_tied = select_with_tiebreak(scores, probs, legal, tol)
    out.update(action_idx=a, selected_eig=float(scores[list(legal).index(a)]), n_tied=n_tied)
    return out
