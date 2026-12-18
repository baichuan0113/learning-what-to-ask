"""The five competitors, all behind one duck-typed interface.

Interface (see harness.run_dialogue)::

    reset(ep)                          -> None        # new episode
    select_query(ep, rng)              -> (kind, payload)
    observe(ep, kind, payload, resp)   -> None        # ingest the user's answer
    rank_unseen(ep)                    -> np.ndarray   # scores over 40 unseen (higher=better)
    theta_hat()  (optional)            -> np.ndarray   # 8-dim utility estimate, for cos(mu,theta*)

`kind` is one of ``"pair"`` / ``"choice"`` / ``"aspect"``. Each method uses its
*native* channel — that is the fair "method vs method" comparison:

| competitor      | channel        | query policy            | what it is                                   |
|-----------------|----------------|-------------------------|----------------------------------------------|
| OursActive      | pair + choice  | active EIG (ours, §8)   | amortized neural posterior over theta (§6/§9)|
| LogisticMAP     | random pair+ch | random                  | L2 logistic point estimate of theta          |
| MeanOfLiked     | random pair+ch | random                  | average phi of chosen items (floor)          |

LogisticMAP / MeanOfLiked are *estimators*, not query policies, so they collect
a random feedback stream (the standard way to isolate inference quality from
query quality, as in test/results.md).

The official PABBO (ICLR'25) is evaluated separately via the authors' code in an
isolated env (see evaluation/pabbo_hpc/ and PABBO_OFFICIAL_HOWTO.md), not here.
"""

from __future__ import annotations

import itertools
import os
from typing import List, Tuple

import numpy as np
import torch

from latent_pref.active import listwise_eig, pairwise_eig
from neural.amortized import AmortizedPreferenceModel
from neural.encoder import DialogueEncoder

ALL_PAIRS = list(itertools.combinations(range(20), 2))

# Trained §9 dialogue encoder, loaded once and shared across episodes.
_ENCODER = None


def _load_encoder() -> DialogueEncoder:
    global _ENCODER
    if _ENCODER is None:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        ck = torch.load(os.path.join(root, "neural", "ckpt", "encoder.pt"),
                        weights_only=False)
        enc = DialogueEncoder(**ck["config"])
        enc.load_state_dict(ck["state_dict"])
        _ENCODER = enc.eval()
    return _ENCODER


# ===========================================================================
# 1. Ours — amortized neural posterior + active EIG selection (Sections 4,5,6,8,9)
# ===========================================================================
class OursActive:
    name = "ours"

    def __init__(self, eig_samples: int = 48, max_sets: int = 120):
        self.eig_samples = eig_samples
        self.max_sets = max_sets

    def reset(self, ep):
        # Amortized posterior: each observe is ONE forward pass of the trained
        # dialogue encoder over the running turn history (no per-turn ELBO).
        self.model = AmortizedPreferenceModel(ep["unseen"], dim=8,
                                              encoder=_load_encoder())

    def select_query(self, ep, rng):
        """argmax expected-information-gain over every pair and a sample of choice-sets."""
        theta = self.model.q.rsample(self.eig_samples).detach()
        best = (-1.0, None, None)
        for (i, j) in ALL_PAIRS:
            eig = float(pairwise_eig(theta, ep["seen"][i], ep["seen"][j]))
            if eig > best[0]:
                best = (eig, "pair", (i, j))
        for _ in range(self.max_sets):
            idxs = tuple(rng.choice(20, size=4, replace=False).tolist())
            eig = float(listwise_eig(theta, ep["seen"][list(idxs)]))
            if eig > best[0]:
                best = (eig, "choice", idxs)
        return best[1], best[2]

    def observe(self, ep, kind, payload, response):
        if kind == "pair":
            i, j = payload
            chosen, rejected = (i, j) if response == i else (j, i)
            self.model.observe_pairwise(ep["seen"][chosen], ep["seen"][rejected])
        else:  # choice
            idxs = list(payload)
            pos = idxs.index(response)
            self.model.observe_choice(ep["seen"][idxs], pos)

    def rank_unseen(self, ep):
        mu, _ = self.model.q.detach_params()
        return (ep["unseen"] @ mu).numpy()

    def theta_hat(self):
        mu, _ = self.model.q.detach_params()
        return mu.numpy()


# ===========================================================================
# Shared random-query collector for the two point-estimate baselines.
# ===========================================================================
class _RandomLog:
    """Collects a random pair/choice feedback stream as (chosen, [rejected])."""

    def reset(self, ep):
        self.log: List[Tuple[int, List[int]]] = []

    def select_query(self, ep, rng):
        if rng.rand() < 0.5:
            return "pair", tuple(ALL_PAIRS[rng.randint(len(ALL_PAIRS))])
        return "choice", tuple(rng.choice(20, size=4, replace=False).tolist())

    def observe(self, ep, kind, payload, response):
        idxs = list(payload)
        self.log.append((response, [x for x in idxs if x != response]))


# ===========================================================================
# 3. Logistic MAP — L2-regularized point estimate on the random stream.
# ===========================================================================
class LogisticMAP(_RandomLog):
    name = "logistic"

    def __init__(self, l2: float = 1.0, steps: int = 150, lr: float = 0.1):
        self.l2, self.steps, self.lr = l2, steps, lr
        self._theta = np.zeros(8)

    def _fit(self, ep):
        if not self.log:
            return np.zeros(8)
        diffs = torch.stack([ep["seen"][c] - ep["seen"][r]
                             for c, rejs in self.log for r in rejs])
        theta = torch.zeros(8, requires_grad=True)
        opt = torch.optim.Adam([theta], lr=self.lr)
        for _ in range(self.steps):
            opt.zero_grad()
            loss = -torch.nn.functional.logsigmoid(diffs @ theta).sum() \
                   + 0.5 * self.l2 * (theta ** 2).sum()
            loss.backward(); opt.step()
        return theta.detach().numpy()

    def rank_unseen(self, ep):
        self._theta = self._fit(ep)
        return ep["unseen"].numpy() @ self._theta

    def theta_hat(self):
        return self._theta


# ===========================================================================
# 4. Mean-of-liked — average phi of chosen items; ignores rejected (weak floor).
# ===========================================================================
class MeanOfLiked(_RandomLog):
    name = "mean_of_liked"

    def __init__(self):
        self._theta = np.zeros(8)

    def rank_unseen(self, ep):
        if not self.log:
            self._theta = np.zeros(8)
        else:
            self._theta = torch.stack([ep["seen"][c] for c, _ in self.log]).mean(0).numpy()
        return ep["unseen"].numpy() @ self._theta

    def theta_hat(self):
        return self._theta
