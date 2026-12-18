"""Stage 3b 8-way ranking losses on the candidate-letter logits at the last prompt position (plan section 14)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def candidate_logits(logits: torch.Tensor, last_index: torch.Tensor, cand_ids) -> torch.Tensor:
    """logits (B, T, V), last_index (B,) -> (B, 8) logits of the candidate letter tokens at the next-token position."""
    b = torch.arange(logits.shape[0], device=logits.device)
    z = logits[b, last_index]                                  # (B, V)
    return z[:, torch.as_tensor(list(cand_ids), device=logits.device)]


def soft_kl(z: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    """KL(pi_T || pi_phi) per example, mean over the batch; pi_phi = softmax over the 8 candidate logits."""
    logp = F.log_softmax(z.float(), dim=-1)
    t = teacher.float()
    logt = torch.where(t > 0, torch.log(t.clamp_min(1e-12)), torch.zeros_like(t))
    return (t * (logt - logp)).sum(-1).mean()


def hard_ce(z: torch.Tensor, hard: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(z.float(), hard)


def ranking_loss(z: torch.Tensor, batch: dict, condition: str) -> torch.Tensor:
    if condition in ("soft", "shuffled"):
        return soft_kl(z, batch["teacher"])
    if condition in ("hard", "teacher"):
        return hard_ce(z, batch["hard"])
    raise ValueError(condition)
