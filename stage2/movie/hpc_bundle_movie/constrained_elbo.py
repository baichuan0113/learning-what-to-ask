"""Range-constrained ELBO wrapper for the MTP validation (task-specific).

The MTP user weights lie in (0, 0.9) per attribute, which the particle oracle
knows via its grid but the original ELBO's N(0, I) Gaussian over theta does
not. Following the sigmoid-transform recipe, we keep the *unconstrained*
mean-field Gaussian latent

    z_i ~ N(mu_i, sigma_i^2)

and define the preference weights through

    theta_i = 0.9 * sigmoid(z_i)            (raw attribute space, in (0, 0.9))
    theta_eff = theta * col_std             (standardized space, where the
                                             likelihood + metrics live)

Nothing in ``latent_pref`` is modified: this wrapper *reuses* the library's
``MeanFieldGaussian`` (now over z), its ``pairwise_log_likelihood``, and the
same sequential-ELBO recipe (Adam on E_q[log lik] - KL(q_z || prior_z), then
prior <- posterior), only inserting the deterministic transform inside the
likelihood closure and the sampling path.

Optional tau-awareness: the simulated user answers with sigmoid(du / tau)
(tau = 0.1), while the model's native likelihood is sigmoid(du). Passing
``tau`` scales the logits by 1/tau in BOTH places the response model is used:
the ELBO's pairwise log-likelihood and the samples handed to the EIG scorer.
With the norm of theta capped by the sigmoid transform, the posterior can no
longer absorb 1/tau into ||theta||, so the correct temperature must be given
explicitly. Default tau=1.0 reproduces the original behavior exactly.

Drop-in compatibility with the harness:
  - ``model.q.rsample(S)``    -> returns S transformed samples on the
                                 *decision scale* theta_eff / tau, so
                                 ``rex.select_query`` / ``pairwise_eig``
                                 score queries under the same
                                 temperature-corrected likelihood the ELBO
                                 uses (with tau=1.0 these are plain
                                 theta_eff samples, as before).
  - ``model.q.detach_params`` -> Monte-Carlo moment-matched (mean, var) of
                                 theta_eff, so ``rex.model_metrics`` computes
                                 pred / cos / pred_std with the same formulas
                                 as the unconstrained rows.
  - ``model.observe_pairwise(phi_c, phi_r, steps=, lr=)`` -> same signature.
"""

from __future__ import annotations

import torch
from torch import Tensor

from latent_pref.likelihoods import pairwise_log_likelihood
from latent_pref.variational import MeanFieldGaussian

THETA_MAX = 0.9
MOMENT_SAMPLES = 2048  # MC samples for moment-matching detach_params()


class _ConstrainedQ:
    """View of the z-space Gaussian in theta_eff space (duck-types the parts
    of MeanFieldGaussian that the harness touches)."""

    def __init__(self, zq: MeanFieldGaussian, col_std: Tensor, tau: float = 1.0):
        self.zq = zq
        self.col_std = col_std
        self.tau = tau
        # Metrics MC uses a private generator so it never perturbs the RNG
        # stream consumed by EIG sampling / ELBO updates.
        self._g = torch.Generator().manual_seed(0)

    def _transform(self, z: Tensor) -> Tensor:
        return THETA_MAX * torch.sigmoid(z) * self.col_std

    def rsample(self, num_samples: int = 1) -> Tensor:
        # Decision-scale samples: EIG consumes sigmoid(sample . dphi), so
        # dividing by tau makes it sigmoid(theta . dphi / tau).
        return self._transform(self.zq.rsample(num_samples)) / self.tau

    def detach_params(self) -> tuple[Tensor, Tensor]:
        with torch.no_grad():
            mu_z, var_z = self.zq.detach_params()
            eps = torch.randn(MOMENT_SAMPLES, self.zq.dim, generator=self._g)
            theta = self._transform(mu_z + var_z.sqrt() * eps)
            return theta.mean(0), theta.var(0)


class ConstrainedELBO:
    """Sequential ELBO with theta = 0.9*sigmoid(z), mirroring
    LatentPreferenceModel.update / observe_pairwise."""

    def __init__(self, col_std: Tensor, dim: int = 8, prior_var: float = 1.0,
                 tau: float = 1.0):
        self.zq = MeanFieldGaussian(dim)                 # q(z), mu=0 rho=-1
        self.prior_mu = torch.zeros(dim)                 # prior over z
        self.prior_var = torch.full((dim,), float(prior_var))
        self.tau = tau
        self.q = _ConstrainedQ(self.zq, col_std, tau)

    def observe_pairwise(self, chosen_phi: Tensor, rejected_phi: Tensor,
                         steps: int = 50, lr: float = 5e-2,
                         num_samples: int = 16) -> None:
        opt = torch.optim.Adam(self.zq.parameters(), lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            z = self.zq.rsample(num_samples)
            theta_eff = self.q._transform(z)
            log_lik = pairwise_log_likelihood(theta_eff / self.tau, chosen_phi,
                                              rejected_phi).mean()
            kl = self.zq.kl_to(self.prior_mu, self.prior_var)
            loss = -(log_lik - kl)
            loss.backward()
            opt.step()
        # Sequential recipe: freshly-updated posterior becomes the next prior.
        self.prior_mu, self.prior_var = self.zq.detach_params()
