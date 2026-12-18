"""Environment (owns the secret) and the policy-facing observation (plan sections 4-5, 14)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from feedback import ALL_GREEN_CODE, encode, wordle_feedback


@dataclass(frozen=True)
class Turn:
    turn: int
    guess: str
    feedback: Tuple[int, ...]
    code: int


@dataclass(frozen=True)
class WordGuessObservation:
    """Everything a policy may see: the ordered vocabulary and the (guess, feedback) history.  No secret."""
    vocab: Tuple[str, ...]
    history: Tuple[Turn, ...]


class WordGuessEnv:
    """The only object that knows the secret.  Policies receive ``observation()``, never the env itself."""

    def __init__(self, vocab, secret_word: str, max_turns: int = 40):
        self.vocab: Tuple[str, ...] = tuple(vocab)
        if secret_word not in self.vocab:
            raise ValueError("secret must be a vocabulary word")
        self._secret = secret_word
        self._secret_idx = self.vocab.index(secret_word)
        self.max_turns = int(max_turns)
        self.turns: List[Turn] = []
        self.solved = False

    # --- evaluation-only accessors (diagnostics / scoring; never passed to a policy) ---
    @property
    def secret_idx(self) -> int:
        return self._secret_idx

    @property
    def secret_word(self) -> str:
        return self._secret

    # --- interaction ---
    @property
    def turns_used(self) -> int:
        return len(self.turns)

    @property
    def budget_exhausted(self) -> bool:
        return self.turns_used >= self.max_turns

    def step(self, guess: str) -> Turn:
        if self.solved:
            raise RuntimeError("episode already solved")
        if self.budget_exhausted:
            raise RuntimeError("turn budget exhausted")
        if guess not in self.vocab:
            raise ValueError(f"illegal guess (not in vocabulary): {guess!r}")
        if any(t.guess == guess for t in self.turns):
            raise ValueError(f"repeated guess: {guess!r}")
        fb = wordle_feedback(self._secret, guess)
        code = encode(fb)
        t = Turn(turn=len(self.turns) + 1, guess=guess, feedback=fb, code=code)
        self.turns.append(t)
        if code == ALL_GREEN_CODE:
            assert guess == self._secret
            self.solved = True
        return t

    def observation(self) -> WordGuessObservation:
        return WordGuessObservation(vocab=self.vocab, history=tuple(self.turns))
