"""Step 4: variational distribution q_lambda(theta).

For each turn t the paper uses a mean-field Gaussian
    q(theta_t) = N(mu_t, Sigma_t).

We parameterise Sigma_t = diag(softplus(rho_t)^2). Diagonal covariance
keeps the per-turn parameter count O(k) and is the standard choice for
amortised / black-box VI.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class MeanFieldGaussian(nn.Module):
    """A single q(theta_t) = N(mu, diag(sigma^2))."""

    def __init__(self, dim: int, init_mu: Tensor | None = None, init_log_sigma: float = -1.0) -> None:
        super().__init__()
        self.dim = dim
        if init_mu is None:
            init_mu = torch.zeros(dim)
        if init_mu.shape != (dim,):
            raise ValueError(f"init_mu must have shape ({dim},), got {tuple(init_mu.shape)}")
        self.mu = nn.Parameter(init_mu.clone())
        # rho parametrises sigma via softplus to keep sigma > 0.
        self.rho = nn.Parameter(torch.full((dim,), init_log_sigma))

    @property
    def sigma(self) -> Tensor:
        return F.softplus(self.rho) + 1e-6

    @property
    def variance(self) -> Tensor:
        return self.sigma ** 2

    def rsample(self, num_samples: int = 1) -> Tensor:
        """Reparameterised samples: theta = mu + sigma * eps, eps~N(0,I).

        Returns a tensor of shape (num_samples, dim).
        """
        eps = torch.randn(num_samples, self.dim, device=self.mu.device, dtype=self.mu.dtype)
        return self.mu + self.sigma * eps

    def entropy(self) -> Tensor:
        # 0.5 * sum(log(2*pi*e*sigma^2)) for diagonal Gaussian.
        return 0.5 * torch.sum(torch.log(2 * math.pi * math.e * self.variance))

    def kl_to_standard_normal(self) -> Tensor:
        # KL(N(mu, sigma^2) || N(0, I)) closed form, summed over dims.
        return 0.5 * torch.sum(self.variance + self.mu ** 2 - 1.0 - torch.log(self.variance))

    def kl_to(self, other_mu: Tensor, other_var: Tensor) -> Tensor:
        """KL(this || N(other_mu, diag(other_var)))."""
        ratio = self.variance / other_var
        return 0.5 * torch.sum(
            ratio + (other_mu - self.mu) ** 2 / other_var - 1.0 - torch.log(ratio)
        )

    def detach_params(self) -> tuple[Tensor, Tensor]:
        """Snapshot (mu, variance) without gradient tracking.

        Used by Step 5 to freeze the previous turn's posterior so it can
        serve as the prior for the next turn's ELBO.
        """
        return self.mu.detach().clone(), self.variance.detach().clone()
