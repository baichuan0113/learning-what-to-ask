"""Shared evaluation harness for the mt_puzzles head-to-head.

Every competitor (ours + the four baselines) is driven through the *same*
dialogue loop, the *same* simulated user, and the *same* ranking metrics, so the
only thing that varies between rows of the results table is the model.

Pipeline
--------
1. ``load_episodes`` pulls N users from ``arianhosseini/mt_puzzles``
   (``movie_recommendation``). Each user has a hidden linear utility
   ``u(d)=theta*.phi(d)`` over 8 attributes, 20 *seen* movies (the query pool)
   and 40 *unseen* movies (the eval pool). Attribute columns are z-scored over
   the row's pool, exactly as ``test/run_experiment.py`` does, so the effective
   truth in standardized space is ``theta_eff = theta* * col_std``.
2. ``UserSim`` answers three kinds of query, all from the same hidden utility:
   - ``pair``   : "A or B?"            -> Bradley-Terry choice
   - ``choice`` : "pick one of K"      -> Plackett-Luce choice
   - ``aspect`` : "do you want high attribute a?" -> sign(theta_eff[a]) + noise
     (this is PEBOL's native aspect channel; see competitors.py).
3. ``run_dialogue`` runs ``turns`` rounds of (select_query -> user answers ->
   observe), recording ranking metrics on the held-out unseen pool after every
   turn, plus the wall-clock time each competitor spends per turn.

A competitor is any object implementing the duck-typed interface in
``competitors.py`` (``reset`` / ``select_query`` / ``observe`` / ``rank_unseen``
/ optional ``theta_hat``).
"""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np
import torch

EPS = 1e-9
# Ranking metrics computed on the 40 unseen movies after every turn.
METRICS = ["ndcg10", "ndcg5", "top1", "rank_true_best", "regret", "spearman", "cos"]


# ---------------------------------------------------------------------------
# Dataset -> per-row episode tensors  (mirrors test/run_experiment.py)
# ---------------------------------------------------------------------------
def load_episodes(n_users: int, sample_seed: int = 0) -> List[dict]:
    """Sample ``n_users`` rows and standardize each row's attribute columns."""
    from datasets import load_dataset
    ds = load_dataset("arianhosseini/mt_puzzles", "movie_recommendation")["test"]
    rng = np.random.RandomState(sample_seed)
    idxs = rng.choice(len(ds), size=n_users, replace=False)

    episodes = []
    for i in idxs:
        row = ds[int(i)]
        theta = torch.tensor(row["user_preference_function"], dtype=torch.float)
        seen_raw = torch.tensor(row["seen_movies_attribute_scores"], dtype=torch.float)
        unseen_raw = torch.tensor(row["unseen_movies_attribute_scores"], dtype=torch.float)
        pool = torch.cat([seen_raw, unseen_raw], dim=0)
        m, s = pool.mean(0), pool.std(0).clamp_min(EPS)
        episodes.append({
            "row_idx": int(i),
            "theta_eff": theta * s,                 # truth in standardized space
            "seen": (seen_raw - m) / s,             # (20, 8) query pool
            "unseen": (unseen_raw - m) / s,         # (40, 8) eval pool
            "u_true_unseen": unseen_raw @ theta,    # raw ground-truth utilities
            "u_true_seen": seen_raw @ theta,
        })
    return episodes


# ---------------------------------------------------------------------------
# Ranking metrics (all on the held-out unseen pool)
# ---------------------------------------------------------------------------
def _ndcg_at_k(order: np.ndarray, u_true: np.ndarray, k: int) -> float:
    rel = (u_true - u_true.min()) / (u_true.max() - u_true.min() + EPS)
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (rel[order[:k]] * disc).sum()
    idcg = (rel[np.argsort(-u_true)[:k]] * disc).sum()
    return float(dcg / (idcg + EPS))


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / (np.sqrt((ra ** 2).sum() * (rb ** 2).sum()) + EPS))


def eval_ranking(pred_scores: np.ndarray, ep: dict, theta_hat=None) -> Dict[str, float]:
    """Score a competitor's predicted utilities for the unseen pool (higher=better)."""
    u_true = ep["u_true_unseen"].numpy()
    order = np.argsort(-pred_scores)
    best = int(np.argmax(u_true))
    spread = u_true.max() - u_true.min() + EPS
    cos = 0.0
    if theta_hat is not None:
        th = np.asarray(theta_hat, dtype=float)
        te = ep["theta_eff"].numpy()
        denom = np.linalg.norm(th) * np.linalg.norm(te) + EPS
        cos = float((th @ te) / denom)
    return {
        "ndcg10": _ndcg_at_k(order, u_true, 10),
        "ndcg5": _ndcg_at_k(order, u_true, 5),
        "top1": float(order[0] == best),
        "rank_true_best": float(np.where(order == best)[0][0]) + 1.0,
        "regret": float((u_true[best] - u_true[order[0]]) / spread),
        "spearman": _spearman(pred_scores, u_true),
        "cos": cos,
    }


# ---------------------------------------------------------------------------
# Simulated user: answers every channel from the same hidden utility.
# ---------------------------------------------------------------------------
class UserSim:
    """Bradley-Terry / Plackett-Luce picks (channels used by ours/PABBO/logistic/
    mean) plus an aspect yes/no/no-preference answer (PEBOL's channel)."""

    def __init__(self, ep: dict, tau: float, seed: int,
                 tau_aspect: float = 0.2, nopref_band: float = 0.08):
        self.u = ep["u_true_seen"].clone()      # (20,) utility of each seen movie
        self.theta = ep["theta_eff"].clone()    # (8,) per-attribute preference
        self.tau = tau
        self.tau_aspect = tau_aspect
        self.nopref_band = nopref_band
        self.g = torch.Generator().manual_seed(seed)

    def choose_pair(self, i: int, j: int) -> int:
        p_i = torch.sigmoid((self.u[i] - self.u[j]) / self.tau)
        return i if torch.rand((), generator=self.g).item() < p_i.item() else j

    def choose_from(self, idxs: List[int]) -> int:
        probs = torch.softmax(self.u[list(idxs)] / self.tau, dim=-1)
        return int(idxs[int(torch.multinomial(probs, 1, generator=self.g).item())])

    def answer_aspect(self, a: int) -> int:
        """+1 = 'yes, I want high attribute a', -1 = 'no', 0 = 'no preference'."""
        w = float(self.theta[a])
        if abs(w) < self.nopref_band:
            return 0
        p_yes = torch.sigmoid(torch.tensor(w / self.tau_aspect))
        return 1 if torch.rand((), generator=self.g).item() < p_yes.item() else -1


# ---------------------------------------------------------------------------
# One dialogue episode for one competitor.
# ---------------------------------------------------------------------------
def run_dialogue(comp, ep: dict, *, turns: int, seed: int, tau: float):
    """Drive ``comp`` through ``turns`` rounds; record a metric trajectory
    (T+1 points incl. the t=0 cold prior) and the mean observe-time per turn."""
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    user = UserSim(ep, tau=tau, seed=seed)
    comp.reset(ep)

    traj = {m: [] for m in METRICS}
    observe_ms = []

    def record():
        scores = comp.rank_unseen(ep)
        th = comp.theta_hat() if hasattr(comp, "theta_hat") else None
        for k, v in eval_ranking(scores, ep, theta_hat=th).items():
            traj[k].append(v)

    record()  # t = 0, cold prior
    for _ in range(turns):
        # Time the full online decision: choosing the next query + updating the
        # belief. This is where our active EIG + iterative ELBO is costly and
        # PABBO's single forward pass is cheap (ranking is eval-only, excluded).
        t0 = time.perf_counter()
        kind, payload = comp.select_query(ep, rng)
        if kind == "pair":
            i, j = payload
            response = user.choose_pair(i, j)
        elif kind == "choice":
            response = user.choose_from(list(payload))
        elif kind == "aspect":
            response = user.answer_aspect(int(payload))
        else:
            raise ValueError(f"unknown query kind {kind!r}")
        comp.observe(ep, kind, payload, response)
        observe_ms.append((time.perf_counter() - t0) * 1e3)
        record()

    traj["observe_ms"] = float(np.mean(observe_ms)) if observe_ms else 0.0
    return traj
