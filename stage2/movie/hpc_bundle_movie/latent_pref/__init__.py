# Latent-preference human-AI interaction package.
#
# Implements steps 1-5 of "Human-AI Interaction with Latent Preferences"
# (April 29, 2026) on top of a pretrained HuggingFace transformer.

from .likelihoods import (
    pairwise_log_likelihood,
    listwise_log_likelihood,
    textual_log_likelihood,
    pointwise_log_likelihood,
)
from .variational import MeanFieldGaussian
from .inference import LatentPreferenceModel, ranking, ucb_ranking
from .active import pairwise_eig, listwise_eig, pointwise_eig

# The text-embedding / generation / dialogue modules need `transformers`.  The
# numeric core above (used by the MTP validations and the Stage-2 teachers)
# does not, so a missing `transformers` must not break `import latent_pref`.
try:
    from .embeddings import LMEmbedder
    from .generation import TextGenerator
    from .user_simulator import UserSimulator
    from .system import DialogueSystem, ActionChoice, ACTIONS, DEFAULT_RESPONSE_BANK
except ImportError:  # pragma: no cover - only when transformers is absent
    LMEmbedder = TextGenerator = UserSimulator = DialogueSystem = ActionChoice = None
    ACTIONS = DEFAULT_RESPONSE_BANK = None

__all__ = [
    "LMEmbedder",
    "TextGenerator",
    "pairwise_log_likelihood",
    "listwise_log_likelihood",
    "textual_log_likelihood",
    "pointwise_log_likelihood",
    "MeanFieldGaussian",
    "LatentPreferenceModel",
    "ranking",
    "ucb_ranking",
    "UserSimulator",
    "pairwise_eig",
    "listwise_eig",
    "pointwise_eig",
    "DialogueSystem",
    "ActionChoice",
    "ACTIONS",
    "DEFAULT_RESPONSE_BANK",
]
