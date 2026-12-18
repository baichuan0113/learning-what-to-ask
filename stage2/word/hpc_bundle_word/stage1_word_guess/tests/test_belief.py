import numpy as np
import pytest

from beliefs import CategoricalELBOBelief, ExactBayesBelief, entropy_nats, kl_nats
from data import load_official_rows
from feedback import feedback_matrix, wordle_feedback, encode


@pytest.fixture(scope="module")
def vocab_and_fb():
    rows = load_official_rows()
    vocab = tuple(rows[0]["wordle_vocab"])
    return vocab, feedback_matrix(vocab), rows[0]["secret_word"]


def test_exact_bayes_properties(vocab_and_fb):
    vocab, fb, secret = vocab_and_fb
    s = vocab.index(secret)
    b = ExactBayesBelief(fb)
    assert abs(b.probs.sum() - 1) < 1e-12 and b.n_consistent == 40
    used = []
    for a in (0, 5, 17):
        code = int(fb[a, s])
        b.update(a, code)
        used.append(a)
        assert abs(b.probs.sum() - 1) < 1e-12 and b.probs[s] > 0
        brute = {k for k in range(40) if all(encode(wordle_feedback(vocab[k], vocab[aa])) == int(fb[aa, s]) for aa in used)}
        assert set(np.flatnonzero(b.probs > 0)) == brute                                # support == brute-force consistent set
    impossible = next(c for c in range(243) if not (fb[0, :] == c).any())          # a pattern no secret produces for action 0
    with pytest.raises(RuntimeError):
        ExactBayesBelief(fb).update(0, impossible)


def test_elbo_matches_analytic_optimum(vocab_and_fb):
    vocab, fb, secret = vocab_and_fb
    s = vocab.index(secret)
    b = CategoricalELBOBelief(fb, steps=ELBO_STEPS_FOR_TESTS, lr=ELBO_LR_FOR_TESTS, beta=1.0, eps=1e-6)
    worst = 0.0
    for a in (0, 5, 17, 22):
        prev = b.probs.copy()
        b.update(a, int(fb[a, s]))
        q = b.probs
        assert np.isfinite(q).all() and abs(q.sum() - 1) < 1e-9 and q[s] > 0
        ana = b.analytic_optimum(a, int(fb[a, s]), prev)
        worst = max(worst, kl_nats(q, ana))
        assert b.last_kl_to_analytic == pytest.approx(kl_nats(q, ana))
    assert worst < 1e-4, worst
    # a highly informative observation must not make the posterior much more entropic
    b2 = CategoricalELBOBelief(fb, steps=ELBO_STEPS_FOR_TESTS, lr=ELBO_LR_FOR_TESTS)
    h0 = entropy_nats(b2.probs)
    b2.update(0, int(fb[0, s]))
    assert entropy_nats(b2.probs) <= h0 + 1e-9


def test_elbo_keeps_refuted_mass_tiny_and_secret_positive(vocab_and_fb):
    vocab, fb, secret = vocab_and_fb
    s = vocab.index(secret)
    b = CategoricalELBOBelief(fb, steps=ELBO_STEPS_FOR_TESTS, lr=ELBO_LR_FOR_TESTS)
    ex = ExactBayesBelief(fb)
    for a in (1, 9, 30):
        b.update(a, int(fb[a, s]))
        ex.update(a, int(fb[a, s]))
    refuted = ex.probs == 0
    assert b.probs[s] > 0 and b.probs[refuted].sum() < 1e-3
    assert np.allclose(b.probs[~refuted] / b.probs[~refuted].sum(), ex.probs[~refuted], atol=1e-6)   # uniform on the version space


import beliefs as _b  # noqa: E402
ELBO_STEPS_FOR_TESTS = _b.ELBO_STEPS_DEFAULT
ELBO_LR_FOR_TESTS = _b.ELBO_LR_DEFAULT
