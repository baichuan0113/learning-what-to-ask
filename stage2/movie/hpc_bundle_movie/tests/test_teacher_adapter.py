import json

import numpy as np
import pytest
import torch

import constrained_elbo as ce
from constrained_elbo import ConstrainedELBO
from latent_pref import LatentPreferenceModel
from master_trace_schema import TEACHERS
from movie_task import episode_from_row
from teacher_adapter import check_transform, run_teacher_episode, stage1_chosen, teacher_config

from conftest import BUNDLE, DEBUG_BANK


def test_transform_theta_is_0_9_sigmoid_z(official_manifest):
    ep = episode_from_row(official_manifest["rows"][0], 0)
    model = ConstrainedELBO(col_std=ep["col_std"], dim=8, prior_var=1.0, tau=0.1)
    assert check_transform(model)
    z = torch.randn(64, 8)
    theta = model.q._transform(z) / ep["col_std"]
    assert torch.allclose(theta, 0.9 * torch.sigmoid(z)) and bool(((theta > 0) & (theta < 0.9)).all())
    with pytest.raises(ValueError):
        check_transform(ConstrainedELBO(col_std=ep["col_std"], dim=8, prior_var=1.0, tau=1.0))
    with pytest.raises(TypeError):
        check_transform(LatentPreferenceModel(item_embeddings=ep["unseen"], dim=8, prior_var=1.0))
    assert ce.THETA_MAX == 0.9
    for t in ("elbo_eig", "elbo_random", "elbo_unc"):
        c = teacher_config(t)
        assert c["transform"] == "theta = 0.9*sigmoid(z)" and c["theta_max"] == 0.9 and c["tau"] == 0.1
    assert teacher_config("particle_bayes_eig")["n_particles"] == 200_000


def test_check_transform_leaves_global_rng_untouched(official_manifest):
    """Regression for Job M-A 523397: the guard drew 4 posterior samples from the global torch RNG before the first
    query, shifting the Stage-1 EIG / ELBO sample stream (ELBO+EIG query-1 agreement fell to 0.64)."""
    ep = episode_from_row(official_manifest["rows"][0], 0)
    model = ConstrainedELBO(col_std=ep["col_std"], dim=8, prior_var=1.0, tau=0.1)
    torch.manual_seed(123)
    state = torch.get_rng_state()
    assert check_transform(model)
    assert torch.equal(state, torch.get_rng_state())
    torch.manual_seed(123)
    a = torch.randn(64, 8)
    torch.manual_seed(123)
    check_transform(model)
    assert torch.equal(a, torch.randn(64, 8))


def test_stage1_bit_exact_replay(official_manifest):
    """All four teachers reproduce the Stage-1 interaction logs exactly (plan 12.6, part A): trajectories, top-1
    curves and (to float32 noise) the posterior cosine."""
    ref = json.load(open(f"{BUNDLE}/results/results_mtp_tau_5turns.json"))
    from master_trace_schema import TEACHER_MODEL_MAP
    for teacher in TEACHERS:
        s1 = TEACHER_MODEL_MAP[teacher]
        for u in range(2):
            ep = episode_from_row(official_manifest["rows"][u], u)
            tr = run_teacher_episode(ep, teacher, seed=10_000 * u, user_model="bradley_terry", turns=5, diagnostics=False)
            assert stage1_chosen(tr["interactions"]) == ref["runs"][s1]["interactions"][u], (teacher, u)
            assert tr["metrics_by_turn"]["top1"] == ref["runs"][s1]["top1"][u], (teacher, u)
            assert max(abs(a - b) for a, b in zip(tr["metrics_by_turn"]["cos"], ref["runs"][s1]["cos"][u])) < 1e-4, (teacher, u)


def test_deterministic_rollout_structure():
    with open(f"{DEBUG_BANK}/train.jsonl") as f:
        raw = json.loads(f.readline())
    ep = episode_from_row(raw, 0)
    for teacher in ("elbo_eig", "elbo_unc"):
        tr = run_teacher_episode(ep, teacher, seed=0, diagnostics=True, diag_particles=5000)
        assert len(tr["interactions"]) == 10 and all(a in ("Yes", "No", "No Preference") for _, _, a in tr["interactions"])
        assert all(len(v) == 11 for v in tr["metrics_by_turn"].values()) and len(tr["theta_hat_by_turn"]) == 11
        assert tr["final"]["rec_idx"] == tr["recommendation_idx"] and 0 <= tr["recommendation_idx"] < 40
        d = tr["diagnostics"]
        assert len(d["ref_p_best_by_turn"]) == 11 and len(d["ref_eig_optimal_by_query"]) == 10
        assert all(v >= 0 for v in d["ref_eig_regret_nats_by_query"]) and 0 <= d["ref_p_best_by_turn"][-1] <= 1
        assert all(0 < v < 0.9 for th in tr["theta_hat_by_turn"] for v in th)
    tr_eig = run_teacher_episode(ep, "elbo_eig", seed=0, diagnostics=False)
    tr_eig2 = run_teacher_episode(ep, "elbo_eig", seed=0, diagnostics=False)
    assert tr_eig["interactions"] == tr_eig2["interactions"]           # same seed -> same rollout, diagnostics or not
