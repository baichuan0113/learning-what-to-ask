"""The Stage-1 movie teachers behind one interface, driven by the Stage-2 environment
(plan section 10, 10.1, 11).  Nothing from Stage 1 is re-implemented: the posterior
(ConstrainedELBO / DiscreteBayesOracle), the query rules and the metrics are the Stage-1
functions called in the Stage-1 order, so that under the Bradley-Terry user the rollout is
bit-identical to mtp_validation.run_episode for all four teachers (checked by stage1_regression.py and the
tests).  Invariant: nothing in this module may draw from the global torch RNG outside the Stage-1 call order.

Frozen belief of the ELBO teachers (plan 10.1): z ~ N(mu, diag sigma^2), theta = 0.9 * sigmoid(z),
theta_eff = theta * col_std, likelihood sigmoid(theta_eff . dphi / tau) with tau = 0.1.  The adapter
refuses any other posterior (check_transform).
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import run_experiment as rex  # noqa: E402
import mtp_validation as mv  # noqa: E402
import constrained_elbo as ce  # noqa: E402
from constrained_elbo import ConstrainedELBO  # noqa: E402
from latent_pref.variational import MeanFieldGaussian  # noqa: E402
from master_trace_schema import BUDGET, STAGE1_METRICS, TEACHER_MODEL_MAP, TEACHERS  # noqa: E402
from movie_environment import MovieEnvironment  # noqa: E402
from movie_task import optimal_unseen  # noqa: E402
from particle_eig_diagnostics import DEFAULT_PARTICLES, DEFAULT_SEED, diagnose  # noqa: E402

THETA_MAX_REQUIRED = 0.9
TAU_REQUIRED = 0.1


def check_transform(model) -> bool:
    """The ELBO teacher must be the Stage-1 range-constrained, tau-aware posterior (plan 10.1)."""
    import torch
    if not isinstance(model, ConstrainedELBO):
        raise TypeError(f"ELBO teacher must be ConstrainedELBO, got {type(model).__name__}")
    if abs(ce.THETA_MAX - THETA_MAX_REQUIRED) > 1e-12:
        raise ValueError(f"THETA_MAX must be {THETA_MAX_REQUIRED}, got {ce.THETA_MAX}")
    if abs(float(model.tau) - TAU_REQUIRED) > 1e-12 or abs(float(model.q.tau) - TAU_REQUIRED) > 1e-12:
        raise ValueError(f"teacher tau must be {TAU_REQUIRED}, got {model.tau}")
    if not isinstance(model.zq, MeanFieldGaussian):
        raise TypeError("latent q(z) must be the Stage-1 MeanFieldGaussian")
    z = torch.tensor([[-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, -3.0, 0.5]])
    expected = THETA_MAX_REQUIRED * torch.sigmoid(z) * model.q.col_std
    if not torch.allclose(model.q._transform(z), expected):
        raise ValueError("posterior transform is not theta = 0.9*sigmoid(z)*col_std")
    # The sample check must NOT consume the global torch RNG: Stage 1 draws the 64 EIG samples / 16 ELBO samples
    # straight after torch.manual_seed(seed), and any extra draw here shifts that stream (this bug made ELBO+EIG /
    # ELBO+Uncertainty disagree with the Stage-1 logs in Job M-A 523397).  fork_rng restores the CPU state on exit.
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        s = model.q.rsample(4) * TAU_REQUIRED / model.q.col_std          # back to theta space
    if not bool(((s > 0) & (s < THETA_MAX_REQUIRED)).all()):
        raise ValueError("posterior samples leave (0, 0.9)")
    return True


def teacher_config(teacher: str) -> dict:
    stage1 = TEACHER_MODEL_MAP[teacher]
    if stage1 == "oracle":
        return {"stage1_model": stage1, "posterior": "grid_particles", "n_particles": mv.N_PARTICLES,
                "grid": "{0.0,...,0.9}^8", "tau": mv.TAU, "query_rule": "closed_form_bald_eig_argmax"}
    rule = {"elbo_eig": "bald_eig_argmax_64_samples", "elbo_random": "uniform_pair",
            "elbo_unc": "uncertainty_sampling_min_abs_mu_diff"}[stage1]
    return {"stage1_model": stage1, "posterior": "mean_field_gaussian_z", "transform": "theta = 0.9*sigmoid(z)",
            "theta_max": ce.THETA_MAX, "tau": mv.TAU, "prior_var": mv.PRIOR_VAR, "inner_steps": mv.INNER_STEPS,
            "lr": 0.05, "elbo_samples": 16, "eig_samples": mv.EIG_SAMPLES if stage1 == "elbo_eig" else None,
            "moment_samples": ce.MOMENT_SAMPLES, "query_rule": rule}


# ---------------------------------------------------------------------------
# snapshots (metrics + posterior mean + recommendation) -- same ops as Stage-1 model_metrics / oracle.metrics
# ---------------------------------------------------------------------------
def _elbo_snapshot(model: ConstrainedELBO, ep: dict):
    import torch
    mu, var = model.q.detach_params()
    unseen = ep["unseen"]
    pred = (unseen @ mu).numpy()
    cos = float(torch.nn.functional.cosine_similarity(mu, ep["theta_eff"], dim=0))
    pred_std = float(((unseen ** 2) @ var).clamp_min(0).sqrt().mean())
    scores = rex.eval_scores(pred, ep, pred_std=pred_std, cos=cos)
    theta_hat = (mu / ep["col_std"]).tolist()
    return scores, theta_hat, int(np.argmax(pred))


def _oracle_snapshot(oracle: mv.DiscreteBayesOracle, ep: dict):
    import torch
    w = oracle.w
    pred = (oracle.u_unseen @ w).numpy()
    mu = oracle.theta_eff.T @ w
    cos = float(torch.nn.functional.cosine_similarity(mu, ep["theta_eff"], dim=0))
    var = (oracle.u_unseen ** 2) @ w - (oracle.u_unseen @ w) ** 2
    pred_std = float(var.clamp_min(0).sqrt().mean())
    scores = rex.eval_scores(pred, ep, pred_std=pred_std, cos=cos)
    theta_hat = (mu / ep["col_std"]).tolist()
    return scores, theta_hat, int(np.argmax(pred))


# ---------------------------------------------------------------------------
# one episode, one teacher
# ---------------------------------------------------------------------------
def run_teacher_episode(ep: dict, teacher: str, seed: int, user_model: str = "deterministic",
                        turns: int = BUDGET, tau_user: float = mv.TAU, no_preference_eps: float = 0.0,
                        diagnostics: bool = True, diag_particles: int = DEFAULT_PARTICLES,
                        diag_seed: int = DEFAULT_SEED, ref=None) -> dict:
    """Mirror of mtp_validation.run_episode with the Stage-2 environment in place of the user."""
    import torch
    assert teacher in TEACHERS, teacher
    stage1 = TEACHER_MODEL_MAP[teacher]
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    sim_user = rex.SimUser(ep["u_true_seen"].clone(), temperature=tau_user, seed=seed) \
        if user_model == "bradley_terry" else None
    env = MovieEnvironment(ep, user_model=user_model, tau=tau_user, seed=seed, no_preference_eps=no_preference_eps,
                           budget=turns, sim_user=sim_user)
    if stage1 == "oracle":
        model = mv.DiscreteBayesOracle(ep, seed)
        snap = lambda: _oracle_snapshot(model, ep)                       # noqa: E731
    else:
        model = ConstrainedELBO(col_std=ep["col_std"], dim=8, prior_var=mv.PRIOR_VAR, tau=mv.TAU)
        check_transform(model)
        snap = lambda: _elbo_snapshot(model, ep)                         # noqa: E731

    metrics: Dict[str, List[float]] = {m: [] for m in STAGE1_METRICS}
    theta_hat: List[List[float]] = []

    def record() -> int:
        sc, th, rec_idx = snap()
        for m in STAGE1_METRICS:
            metrics[m].append(float(sc[m]))
        theta_hat.append([round(float(v), 5) for v in th])
        return rec_idx

    rec_idx = record()                                                   # t = 0 (prior)
    interactions: List[list] = []
    for _ in range(turns):
        if stage1 == "oracle":
            i, j = model.select_query()
        elif stage1 == "elbo_eig":
            _, q = rex.select_query("active", ["pair"], model, ep, rng, mv.EIG_SAMPLES, max_sets=0)
            i, j = q
        elif stage1 == "elbo_random":
            i, j = rex.ALL_PAIRS[rng.randint(len(rex.ALL_PAIRS))]
        else:                                                            # elbo_unc (Stage-1 rule verbatim)
            mu, _ = model.q.detach_params()
            du = ep["seen"] @ mu
            pairs = np.array(rex.ALL_PAIRS)
            gap = np.abs((du[pairs[:, 0]] - du[pairs[:, 1]]).numpy())
            i, j = pairs[int(gap.argmin())]
        i, j = int(i), int(j)
        h = env.ask_idx(i, j)
        answer = h["answer"]
        interactions.append([i, j, answer])
        if answer in ("Yes", "No"):
            c, r = (i, j) if answer == "Yes" else (j, i)
            if stage1 == "oracle":
                model.observe_pair(i, j, picked_i=(c == i))
            else:
                model.observe_pairwise(ep["seen"][c], ep["seen"][r], steps=mv.INNER_STEPS, lr=5e-2)
        rec_idx = record()
    final = env.recommend_idx(rec_idx)
    traj = {"interactions": interactions, "recommendation_idx": rec_idx, "final": final,
            "metrics_by_turn": metrics, "theta_hat_by_turn": theta_hat, "rates": env.rates(),
            "history": env.history, "user_model": user_model,
            "tau_user": float(tau_user) if user_model == "bradley_terry" else None,
            "no_preference_eps": float(no_preference_eps), "teacher_config": teacher_config(teacher)}
    if diagnostics:
        pub = ep["public"]
        best_set, _ = optimal_unseen(np.asarray(ep["u_unseen"]))
        traj["diagnostics"] = diagnose(pub["seen_movies_attribute_scores"], pub["unseen_movies_attribute_scores"],
                                       interactions, best_set, n_particles=diag_particles, seed=diag_seed, tau=mv.TAU,
                                       ref=ref)
    return traj


def stage1_chosen(interactions: List[list]) -> List[List[int]]:
    """Stage-2 [i, j, answer] -> Stage-1 [i, j, chosen index] (Bradley-Terry runs only)."""
    return [[i, j, i if a == "Yes" else j] for i, j, a in interactions]
