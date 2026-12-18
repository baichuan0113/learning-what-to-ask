"""Beliefs over the 40 candidate secrets (plan sections 7-10): exact Bayes (hard filter) and the categorical
sequential ELBO (softened deterministic likelihood, exact expectation over the 40 hypotheses, Adam on logits,
posterior frozen as the next prior).  Mirrors stage2/circuit/hpc_bundle/circuit_validation.py::CategoricalELBO
with the Word Guess likelihood p_eps(y | k, a) = 1 - eps if f(a, w_k) = y else eps / 242.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from feedback import N_PATTERNS

TINY = 1e-12
# Optimiser setting chosen by the convergence diagnostic of plan section 9 (KL(q_ELBO || analytic optimum) < 1e-4 on every
# update), NOT by test performance.  With eps = 1e-6 a refuted hypothesis must move ~19 logit units; at the plan's suggested
# lr 0.05 Adam's step shrinks with the vanishing gradient of the refuted entries (KL 2.2e-1 @100 steps, 3.2e-3 @1600,
# 1.2e-4 @6400 at 2 s/update).  lr 0.5 / 400 steps meets the criterion on all probes (max KL 8.5e-5, refuted mass 1.3e-5,
# 0.13 s/update).  The runner records the KL of every update: on the full 400-row run, 400 steps still left 8.9 % (EIG) /
# 24 % (Random) of the updates at 1.0e-4 < KL <= 1.42e-4 (results/word_guess_prelim_steps400/); 1600 steps at lr 0.5 bring
# the worst recorded contexts to 5.0e-5 (0.5 s/update), so 1600 is the frozen setting (plan section 9: raise steps on the
# convergence diagnostic, never on task performance).
ELBO_STEPS_DEFAULT = 1600
ELBO_LR_DEFAULT = 0.5


def entropy_nats(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def kl_nats(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    m = p > 0
    return float((p[m] * (np.log(p[m]) - np.log(np.maximum(q[m], TINY)))).sum())


class ExactBayesBelief:
    """b_t(k) ∝ b_{t-1}(k) 1{f(a_t, w_k) = y_t}; uniform prior over the vocabulary."""

    def __init__(self, fb_matrix: np.ndarray):
        self.fb = np.asarray(fb_matrix)
        n = self.fb.shape[1]
        self.probs = np.full(n, 1.0 / n, dtype=np.float64)

    def update(self, action_idx: int, code: int) -> None:
        consistent = self.fb[int(action_idx), :] == int(code)
        post = self.probs * consistent
        z = post.sum()
        if not z > 0:
            raise RuntimeError("exact Bayes eliminated every hypothesis: feedback or indexing bug")
        self.probs = post / z
        assert abs(self.probs.sum() - 1.0) < 1e-9

    @property
    def n_consistent(self) -> int:
        return int((self.probs > 0).sum())


class CategoricalELBOBelief:
    """q_t = softmax(lambda_t); at each observation maximise
    L_t(q) = sum_k q(k) log p_eps(y_t | k, a_t) - beta * sum_k q(k) log(q(k) / q_{t-1}(k))
    with Adam on lambda (initialised at log(q_{t-1} + tiny)); q_t is then detached and frozen as the next prior."""

    def __init__(self, fb_matrix: np.ndarray, steps: int = ELBO_STEPS_DEFAULT, lr: float = ELBO_LR_DEFAULT, beta: float = 1.0, eps: float = 1e-6):
        self.fb = np.asarray(fb_matrix)
        self.fb_t = torch.tensor(self.fb, dtype=torch.int64)
        n = self.fb.shape[1]
        self.q = torch.full((n,), 1.0 / n, dtype=torch.float64)
        self.steps, self.lr, self.beta, self.eps = int(steps), float(lr), float(beta), float(eps)
        self.log_consistent = float(np.log(1.0 - self.eps))
        self.log_inconsistent = float(np.log(self.eps / (N_PATTERNS - 1)))
        self.last_elbo: Optional[float] = None
        self.last_kl_to_analytic: Optional[float] = None
        self.n_updates = 0

    @property
    def probs(self) -> np.ndarray:
        return self.q.numpy()

    def log_likelihood(self, action_idx: int, code: int) -> torch.Tensor:
        consistent = self.fb_t[int(action_idx), :] == int(code)
        return torch.where(consistent, torch.tensor(self.log_consistent, dtype=torch.float64),
                           torch.tensor(self.log_inconsistent, dtype=torch.float64))

    def analytic_optimum(self, action_idx: int, code: int, prev: Optional[np.ndarray] = None) -> np.ndarray:
        """q_t(k) ∝ q_{t-1}(k) p_eps(y_t | k, a_t)^(1/beta)  (debugging / convergence reference only)."""
        prev = self.probs if prev is None else np.asarray(prev, dtype=np.float64)
        ll = self.log_likelihood(action_idx, code).numpy()
        logw = np.log(prev + TINY) + ll / self.beta
        logw -= logw.max()
        w = np.exp(logw)
        return w / w.sum()

    def update(self, action_idx: int, code: int) -> None:
        prev = self.q
        log_prev = torch.log(prev + TINY)
        logits = log_prev.clone().requires_grad_(True)
        log_lik = self.log_likelihood(action_idx, code)
        opt = torch.optim.Adam([logits], lr=self.lr)
        elbo = None
        for _ in range(self.steps):
            opt.zero_grad()
            q = torch.softmax(logits, dim=0)
            expected_ll = (q * log_lik).sum()                                  # exact expectation over the 40 hypotheses
            kl = (q * (torch.log(q + TINY) - log_prev)).sum()
            elbo = expected_ll - self.beta * kl
            (-elbo).backward()
            opt.step()
        analytic = self.analytic_optimum(action_idx, code, prev.numpy())
        self.q = torch.softmax(logits, dim=0).detach()                         # posterior -> next prior (frozen)
        self.last_elbo = float(elbo.item()) if elbo is not None else None
        self.last_kl_to_analytic = kl_nats(self.probs, analytic)
        self.n_updates += 1
        assert np.isfinite(self.probs).all() and abs(self.probs.sum() - 1.0) < 1e-9
