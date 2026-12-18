import numpy as np
import pytest

from data import load_official_rows
from feedback import (ALL_GREEN, ALL_GREEN_CODE, GRAY, GREEN, N_PATTERNS, YELLOW, decode, encode, feedback_matrix,
                      feedback_names, vocab_group_id, wordle_feedback)


def test_official_instruction_example():
    assert feedback_names(wordle_feedback("SPARK", "PROOF")) == "yellow,yellow,grey,grey,grey"


def test_duplicate_letters_and_all_green():
    assert wordle_feedback("APPLE", "ALLEY") == (GREEN, YELLOW, GRAY, YELLOW, GRAY)
    assert wordle_feedback("RADON", "RADON") == ALL_GREEN
    assert wordle_feedback("ABBEY", "BABES") == (YELLOW, YELLOW, GREEN, GREEN, GRAY)     # two B's: one green, one yellow
    assert wordle_feedback("ABBEY", "BOBBY") == (YELLOW, GRAY, GREEN, GRAY, GREEN)       # third B in the guess -> grey
    assert wordle_feedback("SPARK", "KRAPS") == (YELLOW, YELLOW, GREEN, YELLOW, YELLOW)
    with pytest.raises(ValueError):
        wordle_feedback("ABC", "ABCDE")


def test_codes_round_trip():
    for c in range(N_PATTERNS):
        assert encode(decode(c)) == c
    assert encode(ALL_GREEN) == ALL_GREEN_CODE == 242 and decode(0) == (0, 0, 0, 0, 0)


def test_feedback_matrix_on_official_vocabularies():
    rows = load_official_rows()
    seen = {}
    for r in rows:
        vocab = tuple(r["wordle_vocab"])
        m = feedback_matrix(vocab)
        assert m.shape == (40, 40) and (np.diag(m) == ALL_GREEN_CODE).all() and m.min() >= 0 and m.max() < N_PATTERNS
        for w in vocab:                                                                # every word vs itself: all green
            assert wordle_feedback(w, w) == ALL_GREEN
        gid = vocab_group_id(vocab)
        assert r["vocab_group_id"] == gid
        if gid in seen:
            assert np.array_equal(seen[gid], m)                                        # depends on the vocabulary only
        seen[gid] = m
        a, k = 3, 7
        assert m[a, k] == encode(wordle_feedback(vocab[k], vocab[a]))                  # [action, secret] orientation
    assert len(seen) == 10
