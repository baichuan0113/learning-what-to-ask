import inspect

import numpy as np

from data import load_official_rows, public_view
from feedback import feedback_matrix
from policies import select_action
import policies
import eig
import beliefs


def test_policy_signatures_do_not_accept_the_secret():
    for fn in (select_action, eig.eig_exact, eig.eig_elbo, eig.select_with_tiebreak, beliefs.CategoricalELBOBelief.update,
               beliefs.ExactBayesBelief.update):
        params = set(inspect.signature(fn).parameters)
        assert not ({"secret", "secret_word", "secret_idx", "row", "env"} & params), fn


def test_public_view_has_no_secret():
    r = load_official_rows(1)[0]
    pv = public_view(r)
    assert "secret_word" not in str(pv) and set(pv) == {"vocab", "vocab_group_id"}


def test_first_guess_identical_within_each_vocabulary_group():
    """The plan's leakage invariant: the deterministic EIG policies' first action depends on the vocabulary only."""
    rows = load_official_rows()
    for method in ("exact_eig", "elbo_eig"):
        by_group = {}
        for r in rows:
            vocab = tuple(r["wordle_vocab"])
            fb = feedback_matrix(vocab)
            probs = np.full(40, 1 / 40)
            sel = select_action(method, probs, np.zeros(40, dtype=bool), fb, eps=1e-6)
            by_group.setdefault(r["vocab_group_id"], set()).add(vocab[sel["action_idx"]])
        assert len(by_group) == 10 and all(len(v) == 1 for v in by_group.values()), (method, by_group)
