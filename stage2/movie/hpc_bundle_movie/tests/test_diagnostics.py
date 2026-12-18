import numpy as np

from particle_eig_diagnostics import ReferencePosterior, diagnose


def _tables(rng):
    seen = 0.6 + np.round(rng.uniform(0, 2.4, size=(20, 8)), 1)
    unseen = 0.6 + np.round(rng.uniform(0, 2.4, size=(40, 8)), 2)
    return seen, unseen


def test_reference_posterior_updates_and_eig():
    rng = np.random.RandomState(1)
    seen, unseen = _tables(rng)
    ref = ReferencePosterior(seen, unseen, n_particles=5000, seed=0)
    e = ref.eig_all_pairs()
    assert e.shape == (190,) and np.all(np.isfinite(e)) and e.min() >= -1e-9 and e.max() <= np.log(2) + 1e-6
    from movie_task import ALL_PAIRS
    best = [3]
    p0 = ref.p_best(best)
    assert 0 <= p0 <= 1
    for k in range(12):
        i, j = ALL_PAIRS[(37 * k) % 190]
        w = ref.w.astype(np.float32)
        pair = ALL_PAIRS.index((i, j))
        before = float(ref.p[pair] @ w)
        ref.update(i, j, "Yes")
        after = float(ref.p[pair] @ ref.w.astype(np.float32))
        assert after >= before - 1e-6          # Bayes: posterior predictive of the observed answer never drops
    w = ref.w
    assert abs(w.sum() - 1) < 1e-9 and w.min() >= 0 and 0 <= ref.p_best(best) <= 1
    ref.reset()
    assert abs(ref.p_best(best) - p0) < 1e-12


def test_diagnose_optimal_flag_and_ignore_no_preference():
    rng = np.random.RandomState(2)
    seen, unseen = _tables(rng)
    ref = ReferencePosterior(seen, unseen, n_particles=3000, seed=0)
    e = ref.eig_all_pairs()
    from movie_task import ALL_PAIRS
    i, j = ALL_PAIRS[int(np.argmax(e))]
    out = diagnose(seen, unseen, [[i, j, "No Preference"], [0, 1, "Yes"]], [0], n_particles=3000, seed=0)
    assert out["ref_eig_optimal_by_query"][0] is True and abs(out["ref_eig_regret_nats_by_query"][0]) < 1e-9
    assert out["ref_p_best_by_turn"][1] == out["ref_p_best_by_turn"][0]          # No Preference = no update
    assert len(out["ref_p_best_by_turn"]) == 3
