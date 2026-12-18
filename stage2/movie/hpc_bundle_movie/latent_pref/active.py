"""Section 8: active clarification via expected information gain.

The paper selects the next action by

    a*_t = arg max_a  E_{y ~ p(y|a)} [ KL( q_{t+1}(theta) || q_t(theta) ) ].

In (approximate) Bayesian inference the expected KL from the current
belief q_t to the post-observation belief q_{t+1}, averaged over the
*predicted* response y, is exactly the mutual information between theta
and the (not-yet-observed) response under the current posterior:

    E_y[ KL(q_{t+1} || q_t) ]  =  I_{q_t}(theta; y | a)
                               =  H[y | a]  -  E_{theta ~ q_t}[ H[y | theta, a] ].

This is the BALD objective. It avoids running a full inner ELBO
optimisation for every hypothetical outcome: we only need Monte-Carlo
samples theta^(s) ~ q_t and the per-action response likelihoods (which
are the same closures used in the ELBO). Both terms are entropies of
*discrete* response distributions, so for the pick-based actions they
are exact; the free-form clarification action is scored against a fixed
bank of candidate response embeddings (Section 3.2), turning it into the
same listwise calculation.

All functions take theta samples of shape (S, k) drawn once from the
current posterior and reused across every candidate, so EIG values are
directly comparable and the whole sweep is a handful of matmuls.
"""

from __future__ import annotations

import torch
from torch import Tensor


# Numerical floor so log(0) never appears in an entropy.
_EPS = 1e-12


def _binary_entropy(p: Tensor) -> Tensor:
    """H[Bernoulli(p)] in nats, elementwise."""
    p = p.clamp(_EPS, 1.0 - _EPS)
    return -(p * p.log() + (1.0 - p) * (1.0 - p).log())


def _categorical_entropy(probs: Tensor) -> Tensor:
    """H[Categorical(probs)] in nats; entropy taken over the last dim."""
    probs = probs.clamp_min(_EPS)
    return -(probs * probs.log()).sum(dim=-1)


def pairwise_eig(theta: Tensor, phi_i: Tensor, phi_j: Tensor) -> Tensor:
    """Expected information gain of showing the pair (i, j).

    theta:  (S, k) posterior samples.
    Outcome y in {i, j} is Bernoulli; p(y=i | theta) = sigmoid(theta^T (phi_i - phi_j)).
    Returns a scalar EIG = H[y] - E_theta[H[y|theta]] in nats.
    """
    diff = phi_i - phi_j                       # (k,)
    p_s = torch.sigmoid(theta @ diff)          # (S,) p(choose i | theta^(s))
    marginal = p_s.mean()                      # predictive p(choose i)
    h_marginal = _binary_entropy(marginal)     # H[y]
    h_conditional = _binary_entropy(p_s).mean()  # E_theta[H[y|theta]]
    return h_marginal - h_conditional


def pointwise_eig(theta: Tensor, phis: Tensor) -> Tensor:
    """Expected information gain of querying a single point (binary feedback).

    theta:  (S, k) posterior samples.
    phis:   (k,) for one candidate, or (M, k) to score M candidates at once.
    Outcome y in {0, 1} is Bernoulli; p(y=1 | theta) = sigmoid(theta^T phi).
    Returns a scalar (single candidate) or (M,) vector of EIG values in nats.

    The single-item sibling of ``pairwise_eig`` -- used for hidden-rule discovery
    where each test triple gets a YES/NO label (this is the BALD score).
    """
    single = phis.dim() == 1
    mat = phis.unsqueeze(0) if single else phis        # (M, k)
    p_s = torch.sigmoid(theta @ mat.T)                 # (S, M) p(y=1 | theta^(s))
    marginal = p_s.mean(dim=0)                         # (M,) predictive p(y=1)
    h_marginal = _binary_entropy(marginal)             # H[y]
    h_conditional = _binary_entropy(p_s).mean(dim=0)   # E_theta[H[y|theta]]
    eig = h_marginal - h_conditional                   # (M,)
    return eig[0] if single else eig


def listwise_eig(theta: Tensor, candidate_phis: Tensor) -> Tensor:
    """Expected information gain of showing a candidate set (or response bank).

    theta:           (S, k) posterior samples.
    candidate_phis:  (M, k) embeddings of the M discrete outcomes.
    Outcome y is categorical with p(y=m | theta) = softmax_m(theta^T phi_m).
    Returns scalar EIG = H[y] - E_theta[H[y|theta]] in nats.

    Used both for ``show_candidates`` (outcomes are corpus items) and for
    ``ask_clarification`` (outcomes are entries of a response bank).
    """
    logits = theta @ candidate_phis.T          # (S, M)
    probs_s = torch.softmax(logits, dim=-1)    # (S, M) per-sample response dist
    marginal = probs_s.mean(dim=0)             # (M,) predictive response dist
    h_marginal = _categorical_entropy(marginal)            # H[y]
    h_conditional = _categorical_entropy(probs_s).mean()   # E_theta[H[y|theta]]
    return h_marginal - h_conditional
