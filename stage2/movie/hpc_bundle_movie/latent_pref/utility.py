"""Step 1: utility, ranking, and the latent state.

Paper notation:
    u(d, theta_t) = theta_t^T phi(d)
    d_t* = argmax_{d in D} theta_t^T phi(d)

Theta_t is *hidden*; in this module we provide deterministic helpers
that take a concrete preference vector (e.g. a posterior mean mu_t) and
return scores or rankings.
"""

from __future__ import annotations

import torch
from torch import Tensor


def utility(theta: Tensor, item_embeddings: Tensor) -> Tensor:
    """Return u(d, theta) for every item.

    theta:           (k,)
    item_embeddings: (N, k)
    returns:         (N,) tensor of scores theta^T phi(d).
    """
    if theta.dim() != 1:
        raise ValueError(f"theta must be 1-D, got shape {tuple(theta.shape)}")
    if item_embeddings.dim() != 2 or item_embeddings.size(-1) != theta.size(0):
        raise ValueError(
            "item_embeddings must be (N, k) with k matching theta; "
            f"got {tuple(item_embeddings.shape)} vs theta dim {theta.size(0)}"
        )
    return item_embeddings @ theta


def top_k(theta: Tensor, item_embeddings: Tensor, k: int = 1) -> tuple[Tensor, Tensor]:
    """Return (scores, indices) for the top-k items under utility(theta, .)."""
    scores = utility(theta, item_embeddings)
    k = min(k, scores.size(0))
    top_scores, top_idx = torch.topk(scores, k=k)
    return top_scores, top_idx


def argmax(theta: Tensor, item_embeddings: Tensor) -> int:
    """Single best item index d_t* under known theta_t."""
    return int(torch.argmax(utility(theta, item_embeddings)).item())
