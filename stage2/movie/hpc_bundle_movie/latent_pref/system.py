"""Dialogue system that picks an action and updates its belief.

Implements the Section 8 *interface* (the system chooses an action a_t)
with a deliberately simple **random** policy -- per the milestone,
proper KL-driven active question selection is left for later.

Action space:
    1. ``ask_clarification``  -- generate a free-form question and
       receive a textual response (Section 3.2 likelihood).
    2. ``show_pair``           -- show two random items, receive a
       pairwise preference (Section 3.1, eq. 1).
    3. ``show_candidates``     -- show K random items, receive a single
       pick (Section 3.1, eq. 2).

After the user's response, ``LatentPreferenceModel.observe_*`` runs the
Step-5 sequential ELBO update.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

import torch
from torch import Tensor

from .active import listwise_eig, pairwise_eig
from .embeddings import LMEmbedder
from .generation import TextGenerator
from .inference import LatentPreferenceModel
from .user_simulator import UserSimulator


ACTIONS = ("ask_clarification", "show_pair", "show_candidates")


# Fixed bank of candidate free-form responses used ONLY to score the
# information gain of ``ask_clarification`` (Section 8 + Section 3.2). The
# real user reply is still free text encoded by g(r); this bank is just a
# discrete proxy for the response distribution so clarification competes on
# the same expected-information-gain scale as the pick-based actions. The
# phrases span the preference axes named in the paper -- technical depth,
# novelty, optimistic vs. dark tone, action vs. reflection.
DEFAULT_RESPONSE_BANK = (
    "I want something fast-paced and full of action.",
    "I'd prefer something slow, quiet, and reflective.",
    "Give me something dark, bleak, and unsettling.",
    "I'm in the mood for something light, warm, and optimistic.",
    "I like cerebral, intellectually demanding stories.",
    "I want emotional, character-driven drama.",
    "Surprise me with something strange and original.",
    "I'd like a familiar, comforting crowd-pleaser.",
)


@dataclass
class ActionChoice:
    """A concrete action instantiation selected by the active policy."""

    kind: str                       # one of ACTIONS
    eig: float                      # expected information gain (nats)
    pair: Tuple[int, int] | None = None      # (i, j) for show_pair
    idxs: List[int] | None = None            # candidate indices for show_candidates


@dataclass
class DialogueTurn:
    action: str
    system_utterance: str
    user_utterance: str
    extra: dict = field(default_factory=dict)


class DialogueSystem:
    """Glue between LatentPreferenceModel + UserSimulator + generator."""

    def __init__(
        self,
        items: Sequence[str],
        item_embeddings: Tensor,
        model: LatentPreferenceModel,
        embedder: LMEmbedder,
        user: UserSimulator,
        generator: TextGenerator | None,
        candidate_set_size: int = 4,
        seed: int | None = None,
        active: bool = True,
        eig_samples: int = 128,
        response_bank: Sequence[str] | None = None,
    ) -> None:
        self.items = list(items)
        self.item_embeddings = item_embeddings
        self.model = model
        self.embedder = embedder
        self.user = user
        self.generator = generator
        self.candidate_set_size = candidate_set_size
        self.rng = random.Random(seed)
        self.history: List[DialogueTurn] = []

        # Active-elicitation (Section 8) configuration.
        self.active = active
        self.eig_samples = eig_samples
        bank = list(response_bank) if response_bank is not None else list(DEFAULT_RESPONSE_BANK)
        self.response_bank = bank
        # Pre-encode the response bank once (frozen embedder) for EIG scoring.
        self.response_bank_phis = embedder.encode(bank) if bank else None

    # ------------------------------------------------------------------
    # Section 8: action selection.
    # ------------------------------------------------------------------
    def choose_action(self) -> str:
        """Random action TYPE (legacy stub, kept for comparison/tests)."""
        return self.rng.choice(ACTIONS)

    def select_action(self) -> ActionChoice:
        """Pick the highest expected-information-gain instantiation.

        Implements  a*_t = arg max_a E_y[ KL(q_{t+1} || q_t) ]  by ranking
        every concrete pair, every candidate set, and the clarification
        action (scored against the response bank) by the equivalent mutual
        information I_q(theta; y | a). One batch of posterior samples is
        drawn and reused so all EIG values are directly comparable.

        Falls back to a uniform-random action type when ``active=False``.
        """
        n = len(self.items)
        if not self.active:
            kind = self.rng.choice(ACTIONS) # randomly choose 1 action
            if kind == "show_pair":
                i, j = self.rng.sample(range(n), 2)
                return ActionChoice(kind, eig=float("nan"), pair=(i, j))
            if kind == "show_candidates":
                idxs = self.rng.sample(range(n), self.candidate_set_size)
                return ActionChoice(kind, eig=float("nan"), idxs=idxs)
            return ActionChoice(kind, eig=float("nan"))

        with torch.no_grad():
            theta = self.model.q.rsample(self.eig_samples).to(self.item_embeddings.device) # sample theta from q
            phis = self.item_embeddings # embeddings for item(movie)

            best = ActionChoice(kind="ask_clarification", eig=float("-inf")) # initilize best action by -inf info gain

            # show_pair: score every unordered pair (i, j).
            for i, j in itertools.combinations(range(n), 2): # loops over every unordered pair of items
                eig = float(pairwise_eig(theta, phis[i], phis[j]))
                if eig > best.eig:
                    best = ActionChoice("show_pair", eig=eig, pair=(i, j))

            # show_candidates: score every candidate set of the configured size.
            k = min(self.candidate_set_size, n)
            for combo in itertools.combinations(range(n), k): # loops over every unordered set of items
                eig = float(listwise_eig(theta, phis[list(combo)]))
                if eig > best.eig:
                    best = ActionChoice("show_candidates", eig=eig, idxs=list(combo))

            # ask_clarification: score the free-form question against the
            # fixed response bank
            if self.response_bank_phis is not None:
                bank = self.response_bank_phis.to(theta.device) # fixed response bank
                eig = float(listwise_eig(theta, bank))
                if eig > best.eig:
                    best = ActionChoice("ask_clarification", eig=eig)

        return best

    # ------------------------------------------------------------------
    # System utterance generators
    # ------------------------------------------------------------------
    def _format_history(self) -> List[str]:
        lines: List[str] = []
        for t in self.history:
            # A user-initiated turn (e.g. the opener) has no system line.
            if t.system_utterance:
                lines.append(f"System: {t.system_utterance}")
            lines.append(f"User: {t.user_utterance}")
        return lines

    # ------------------------------------------------------------------
    # User-initiated turn (e.g. the conversation opener).
    # ------------------------------------------------------------------
    def receive_user_message(
        self,
        message: str,
        run_update: bool = True,
        update_kw: dict | None = None,
    ) -> DialogueTurn:
        """Record a user-initiated message and optionally update the belief.

        Used to bootstrap the dialogue: the user opens with a generic query
        (\"Recommend a movie for me.\") that carries no preference signal, so
        the demo passes ``run_update=False`` to skip the ELBO step -- the
        ranking is unchanged but the message enters the history so later
        clarification questions have conversational context.

        When ``run_update=True`` the message is treated as free-form textual
        feedback (Section 3.2): encoded via g(r) and folded in through
        ``observe_text``.
        """
        if run_update:
            update_kw = update_kw or {"steps": 80, "lr": 5e-2}
            g_r = self.embedder.encode([message])[0]
            self.model.observe_text(g_r, **update_kw)
        turn = DialogueTurn(
            action="user_query",
            system_utterance="",
            user_utterance=message,
            extra={"run_update": run_update},
        )
        self.history.append(turn)
        return turn

    def _generate_clarification(self) -> str:
        if self.generator is None:
            templates = [
                "What kind of mood are you in the mood for?",
                "Should I lean toward something fast-paced or slow and reflective?",
                "Any tone preference -- darker or more optimistic?",
                "Do you want something familiar or surprising?",
            ]
            return self.rng.choice(templates)
        system_prompt = (
            "You are a movie recommendation assistant trying to learn the "
            "user's taste. Ask ONE short clarification question (one sentence). "
            "Do not recommend any movie yet. Do not repeat earlier questions."
        )
        history_block = "\n".join(self._format_history()[-6:]) or "(start of conversation)"
        user_prompt = (
            f"Conversation so far:\n{history_block}\n\n"
            "Now ask the user your next clarification question."
        )
        return self.generator.generate(
            user_prompt,
            system_prompt=system_prompt,
            max_new_tokens=40,
            temperature=0.7,
        )

    def _format_pair(self, i: int, j: int) -> str:
        return (
            f"Which sounds more appealing right now -- "
            f"(A) \"{self.items[i]}\" or (B) \"{self.items[j]}\"?"
        )

    def _format_candidates(self, idxs: Sequence[int]) -> str:
        bullets = "\n".join(
            f"  ({chr(ord('A') + n)}) {self.items[i]}" for n, i in enumerate(idxs)
        )
        return f"Pick the one you'd watch tonight:\n{bullets}"

    # ------------------------------------------------------------------
    # One full dialogue turn
    # ------------------------------------------------------------------
    def step(self, update_kw: dict | None = None) -> DialogueTurn:
        update_kw = update_kw or {"steps": 80, "lr": 5e-2}
        choice = self.select_action()
        action = choice.kind
        history_strs = self._format_history()

        if action == "ask_clarification":
            question = self._generate_clarification()
            response = self.user.respond_text(question, history=history_strs)
            g_r = self.embedder.encode([response])[0]
            self.model.observe_text(g_r, **update_kw)
            turn = DialogueTurn(action, question, response, extra={"eig": choice.eig})

        elif action == "show_pair":
            i, j = choice.pair
            question = self._format_pair(i, j)
            choice_idx = self.user.choose_pair(self.item_embeddings[i], self.item_embeddings[j]) # 0 or 1, choose by hidden preference
            chosen_idx, rejected_idx = (i, j) if choice_idx == 0 else (j, i)
            response = f"({'A' if choice_idx == 0 else 'B'}) {self.items[chosen_idx]}"
            self.model.observe_pairwise(
                self.item_embeddings[chosen_idx],
                self.item_embeddings[rejected_idx],
                **update_kw,
            )
            turn = DialogueTurn(
                action, question, response,
                extra={"chosen": chosen_idx, "rejected": rejected_idx, "eig": choice.eig},
            )

        elif action == "show_candidates":
            idxs = choice.idxs
            question = self._format_candidates(idxs)
            cand_phis = self.item_embeddings[idxs]
            chosen_in_set = self.user.choose_from(cand_phis)
            chosen_idx = idxs[chosen_in_set]
            response = f"({chr(ord('A') + chosen_in_set)}) {self.items[chosen_idx]}"
            self.model.observe_choice(cand_phis, chosen_in_set, **update_kw)
            turn = DialogueTurn(
                action, question, response,
                extra={"candidates": list(idxs), "chosen": chosen_idx, "eig": choice.eig},
            )
        else:
            raise ValueError(f"unknown action {action!r}")

        self.history.append(turn)
        return turn
