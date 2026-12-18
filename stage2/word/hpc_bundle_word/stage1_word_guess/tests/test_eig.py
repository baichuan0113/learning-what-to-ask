import numpy as np

from beliefs import ExactBayesBelief, entropy_nats
from data import load_official_rows
from eig import conditional_entropy_eps, eig_elbo, eig_exact, partition_mass, select_with_tiebreak
from feedback import feedback_matrix, N_PATTERNS


def _fb():
    rows = load_official_rows()
    vocab = tuple(rows[0]["wordle_vocab"])
    return vocab, feedback_matrix(vocab), vocab.index(rows[0]["secret_word"])


def test_eig_exact_bounds_and_bincount_equivalence():
    vocab, fb, s = _fb()
    q = np.full(40, 1 / 40)
    acts = list(range(40))
    e = eig_exact(q, fb, acts)
    assert (e >= -1e-12).all() and (e <= entropy_nats(q) + 1e-9).all()
    for a in (0, 7, 39):                                                   # plan section 12 reference formula
        mass = np.bincount(fb[a, :], weights=q, minlength=N_PATTERNS)
        h = -(mass[mass > 0] * np.log(mass[mass > 0])).sum()
        assert abs(e[a] - h) < 1e-12
    mass = partition_mass(q, fb, acts)
    assert np.allclose(mass.sum(axis=1), 1.0)


def test_eig_point_mass_is_zero_and_elbo_variant():
    vocab, fb, s = _fb()
    q = np.zeros(40); q[s] = 1.0
    assert np.abs(eig_exact(q, fb, list(range(40)))).max() < 1e-12
    e = eig_elbo(q, fb, list(range(40)), 1e-6)
    assert np.abs(e).max() < 1e-4                                          # smoothing term only
    q = np.full(40, 1 / 40)
    ex, el = eig_exact(q, fb, list(range(40))), eig_elbo(q, fb, list(range(40)), 1e-6)
    assert np.abs(ex - el).max() < 1e-3 and conditional_entropy_eps(1e-6) > 0
    assert (el >= -1e-9).all()


def test_tiebreak_deterministic():
    q = np.array([0.1, 0.4, 0.4, 0.1])
    acts = [0, 1, 2, 3]
    assert select_with_tiebreak(np.array([1.0, 2.0, 2.0, 1.0]), q, acts) == (1, 2)       # tie -> larger q -> tie -> earliest
    assert select_with_tiebreak(np.array([1.0, 2.0, 2.0 - 1e-15, 1.0]), q, acts) == (1, 2)
    assert select_with_tiebreak(np.array([3.0, 2.0, 2.0, 1.0]), q, acts) == (0, 1)
    q14 = np.zeros(14); q14[10:14] = [0.2, 0.2, 0.3, 0.3]                                  # q is indexed by vocabulary index
    assert select_with_tiebreak(np.array([2.0, 2.0, 2.0, 2.0]), q14, [10, 11, 12, 13]) == (12, 4)
    a1 = select_with_tiebreak(np.array([1.0, 2.0, 2.0, 1.0]), q, acts)
    a2 = select_with_tiebreak(np.array([1.0, 2.0, 2.0, 1.0]), q, acts)
    assert a1 == a2


def test_exact_eig_after_updates_is_bounded_by_entropy():
    vocab, fb, s = _fb()
    b = ExactBayesBelief(fb)
    for a in (2, 11):
        b.update(a, int(fb[a, s]))
    legal = [k for k in range(40) if k not in (2, 11)]
    e = eig_exact(b.probs, fb, legal)
    assert (e <= entropy_nats(b.probs) + 1e-9).all() and (e >= -1e-12).all()
