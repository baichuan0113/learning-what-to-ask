"""Steps 4 and 5: ELBO inference and sequential online updates.

Step 4 - ELBO:
    L(q) = E_q[ log p(y_{1:t}, theta_{1:t} | a_{1:t}) - log q(theta_{1:t}) ]
        = sum_t E_q[ log p(y_t | theta_t) ] - KL( q(theta_t) || prior_t )

Because we assume theta_t = theta is *stationary* (Section 1), we
maintain a single q(theta) whose prior at turn t is the posterior from
turn t-1. Each new observation y_t shifts that posterior. This is the
"initialize with previous variational parameters, take several
stochastic gradient steps on ELBO, re-rank items" recipe in Step 5.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Tuple

import torch
from torch import Tensor

from .likelihoods import (
    listwise_log_likelihood,
    pairwise_log_likelihood,
    textual_log_likelihood,
)
from .utility import top_k
from .variational import MeanFieldGaussian


# A "log-likelihood closure" maps reparameterised theta samples (S, k)
# to a (S,) vector of log p(y_t | theta). Each turn produces one closure.
LogLikFn = Callable[[Tensor], Tensor]


@dataclass
class TurnRecord:
    """Bookkeeping for one interaction turn."""

    kind: str  # "pairwise" | "listwise" | "textual"
    payload: dict
    posterior_mu: Tensor
    posterior_sigma: Tensor


def ranking(mu: Tensor, item_embeddings: Tensor, k: int = 10) -> Tuple[Tensor, Tensor]:
    """Rank items by posterior expectation s(d) = mu^T phi(d) (Section 7)."""
    return top_k(mu, item_embeddings, k=k)


def ucb_ranking(
    mu: Tensor,
    sigma: Tensor,
    item_embeddings: Tensor,
    beta: float = 1.0,
    k: int = 10,
) -> Tuple[Tensor, Tensor]:
    """UCB exploration score (Section 7).

    s_UCB(d) = mu^T phi(d) + beta * sqrt(phi(d)^T diag(sigma^2) phi(d)).
    """
    mean_score = item_embeddings @ mu
    var_score = (item_embeddings ** 2) @ (sigma ** 2)
    score = mean_score + beta * torch.sqrt(var_score.clamp(min=0.0))
    k = min(k, score.size(0))
    top_scores, top_idx = torch.topk(score, k=k)
    return top_scores, top_idx


class LatentPreferenceModel:
    """End-to-end latent-preference inference engine.

    Wraps a frozen LLM embedder, an item corpus, and a mean-field
    Gaussian posterior over the latent preference vector theta.
    Implements steps 1-5 of the paper.
    """

    def __init__(
        self,
        item_embeddings: Tensor,
        dim: int,
        prior_mu: Tensor | None = None,
        prior_var: float = 1.0,
        device: str | torch.device = "cpu",
    ) -> None:
        self.device = torch.device(device)
        if item_embeddings.size(-1) != dim:
            raise ValueError(
                f"item_embeddings dim {item_embeddings.size(-1)} != model dim {dim}"
            )
        self.item_embeddings = item_embeddings.to(self.device)
        self.dim = dim

        # The "prior" used when computing the KL term of the ELBO. After
        # each turn we *replace* it with the previous posterior so the
        # next ELBO is q_t || q_{t-1} (Step 5).
        if prior_mu is None:
            prior_mu = torch.zeros(dim)
        self.prior_mu: Tensor = prior_mu.to(self.device)
        self.prior_var: Tensor = torch.full((dim,), float(prior_var), device=self.device)

        self.q = MeanFieldGaussian(dim, init_mu=self.prior_mu).to(self.device)
        self.history: List[TurnRecord] = []

    # ------------------------------------------------------------------
    # Step 4: ELBO
    # ------------------------------------------------------------------
    def elbo(self, log_lik_fn: LogLikFn, num_samples: int = 16) -> Tensor:
        """Single-turn ELBO using current prior (mu_prev, var_prev)."""
        theta = self.q.rsample(num_samples)              # (S, k)
        log_lik = log_lik_fn(theta).mean()               # MC estimate
        kl = self.q.kl_to(self.prior_mu, self.prior_var)
        return log_lik - kl

    # ------------------------------------------------------------------
    # Step 5: sequential online updates
    # ------------------------------------------------------------------
    def update(
        self,
        log_lik_fn: LogLikFn, # input
        steps: int = 100,
        lr: float = 5e-2,
        num_samples: int = 16,
    ) -> List[float]:
        """Take several stochastic gradient steps on the ELBO.

        Returns the trajectory of ELBO values (useful for diagnostics).
        Following Step 5 we *do not* re-initialise q from scratch -- we
        simply continue optimising the existing (mu, sigma) parameters.
        """
        opt = torch.optim.Adam(self.q.parameters(), lr=lr) # creates an Adam optimizer for the parameters of self.q
        losses: List[float] = []
        for _ in range(steps):
            opt.zero_grad()
            loss = -self.elbo(log_lik_fn, num_samples=num_samples)
            loss.backward()
            opt.step()
            losses.append(float(-loss.detach()))
        # Roll the freshly-updated posterior in as the prior for the next turn.
        self.prior_mu, self.prior_var = self.q.detach_params()
        return losses

    # ------------------------------------------------------------------
    # Convenience: per-likelihood entry points
    # ------------------------------------------------------------------
    def observe_pairwise(self, chosen_phi: Tensor, rejected_phi: Tensor, **kw) -> List[float]:
        chosen_phi = chosen_phi.to(self.device)
        rejected_phi = rejected_phi.to(self.device)
        fn: LogLikFn = lambda theta: pairwise_log_likelihood(theta, chosen_phi, rejected_phi)
        losses = self.update(fn, **kw) # update, qt -> qt+1
        mu, var = self.q.detach_params() 
        self.history.append(TurnRecord(
            kind="pairwise",
            payload={"chosen_phi": chosen_phi.cpu(), "rejected_phi": rejected_phi.cpu()},
            posterior_mu=mu.cpu(),
            posterior_sigma=var.sqrt().cpu(),
        ))
        return losses

    def observe_choice(self, candidate_phis: Tensor, chosen_index: int, **kw) -> List[float]:
        candidate_phis = candidate_phis.to(self.device)
        fn: LogLikFn = lambda theta: listwise_log_likelihood(theta, candidate_phis, chosen_index)
        losses = self.update(fn, **kw)
        mu, var = self.q.detach_params()
        self.history.append(TurnRecord(
            kind="listwise",
            payload={"candidate_phis": candidate_phis.cpu(), "chosen_index": chosen_index},
            posterior_mu=mu.cpu(),
            posterior_sigma=var.sqrt().cpu(),
        ))
        return losses

    def observe_text(
        self,
        feedback_embedding: Tensor,
        partition_embeddings: Tensor | None = None,
        **kw,
    ) -> List[float]:
        feedback_embedding = feedback_embedding.to(self.device)
        if partition_embeddings is not None:
            partition_embeddings = partition_embeddings.to(self.device)
        fn: LogLikFn = lambda theta: textual_log_likelihood(
            theta, feedback_embedding, partition_embeddings
        )
        losses = self.update(fn, **kw)
        mu, var = self.q.detach_params()
        self.history.append(TurnRecord(
            kind="textual",
            payload={"feedback_embedding": feedback_embedding.cpu()},
            posterior_mu=mu.cpu(),
            posterior_sigma=var.sqrt().cpu(),
        ))
        return losses

    # ------------------------------------------------------------------
    # Re-ranking after each update
    # ------------------------------------------------------------------
    def rank(self, k: int = 10, ucb: bool = False, beta: float = 1.0) -> Tuple[Tensor, Tensor]:
        mu, var = self.q.detach_params()
        if ucb:
            return ucb_ranking(mu, var.sqrt(), self.item_embeddings, beta=beta, k=k)
        return ranking(mu, self.item_embeddings, k=k)
