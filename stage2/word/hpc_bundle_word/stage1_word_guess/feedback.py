"""Wordle feedback (plan section 5) and per-vocabulary feedback matrices (section 6).

Encoding: 0 = grey, 1 = yellow, 2 = green; code(y) = sum_i y_i * 3**i in [0, 242]; all green = 242.
Duplicate letters follow the standard two-pass rule (greens first, then yellows while the secret still has an
unmatched copy of the letter).  The official simulator source (``WordleRuleBasedUserSimulator``) could not be located
(see run_manifest.json / README); the official instruction's SPARK/PROOF example is reproduced and unit-tested.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from functools import lru_cache
from typing import Sequence, Tuple

import numpy as np

GRAY, YELLOW, GREEN = 0, 1, 2
WORD_LENGTH = 5
N_PATTERNS = 3 ** WORD_LENGTH                 # 243
ALL_GREEN = tuple([GREEN] * WORD_LENGTH)
COLOR_NAMES = {GRAY: "grey", YELLOW: "yellow", GREEN: "green"}


def wordle_feedback(secret: str, guess: str) -> Tuple[int, ...]:
    """Standard two-pass Wordle feedback (greens first, then yellows against the remaining letter multiset)."""
    if len(secret) != WORD_LENGTH or len(guess) != WORD_LENGTH:
        raise ValueError(f"words must have {WORD_LENGTH} letters: {secret!r}, {guess!r}")
    out = [GRAY] * WORD_LENGTH
    remaining = Counter(secret)
    for i in range(WORD_LENGTH):
        if guess[i] == secret[i]:
            out[i] = GREEN
            remaining[guess[i]] -= 1
    for i in range(WORD_LENGTH):
        if out[i] == GREEN:
            continue
        if remaining[guess[i]] > 0:
            out[i] = YELLOW
            remaining[guess[i]] -= 1
    return tuple(out)


def encode(feedback: Sequence[int]) -> int:
    return int(sum(int(y) * 3 ** i for i, y in enumerate(feedback)))


def decode(code: int) -> Tuple[int, ...]:
    code = int(code)
    if not 0 <= code < N_PATTERNS:
        raise ValueError(code)
    return tuple((code // 3 ** i) % 3 for i in range(WORD_LENGTH))


ALL_GREEN_CODE = encode(ALL_GREEN)            # 242


def feedback_names(feedback: Sequence[int]) -> str:
    return ",".join(COLOR_NAMES[int(y)] for y in feedback)


def vocab_group_id(vocab: Sequence[str]) -> str:
    """Stable id of the ORDERED 40-word vocabulary (plan section 3)."""
    return hashlib.sha256("\n".join(vocab).encode()).hexdigest()[:16]


@lru_cache(maxsize=64)
def _matrix_cached(vocab: Tuple[str, ...]) -> np.ndarray:
    n = len(vocab)
    m = np.zeros((n, n), dtype=np.int16)
    for a, guess in enumerate(vocab):
        for k, secret in enumerate(vocab):
            m[a, k] = encode(wordle_feedback(secret, guess))
    m.setflags(write=False)
    return m


def feedback_matrix(vocab: Sequence[str]) -> np.ndarray:
    """feedback_code[action_idx, secret_idx] for one vocabulary (cached by the ordered vocabulary; depends on the
    vocabulary only, never on a row's secret).  Sanity: diagonal all green, every entry in [0, 242]."""
    m = _matrix_cached(tuple(vocab))
    assert (np.diag(m) == ALL_GREEN_CODE).all(), "diagonal must be all green"
    assert m.min() >= 0 and m.max() < N_PATTERNS
    return m
