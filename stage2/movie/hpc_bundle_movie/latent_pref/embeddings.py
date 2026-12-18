"""Pretrained-LLM embedding backbone.

Both items d and free-form textual feedback r are mapped into the same
R^k space so that they can be compared with the latent preference vector
theta in R^k.

In the paper notation:
    phi(d)  -- item embedding         (Section 1)
    g(r)    -- text feedback embedding (Section 3.2)

We use a sentence-style mean-pooled BERT-family encoder. Any HuggingFace
checkpoint that returns ``last_hidden_state`` works; the default
("sentence-transformers/all-MiniLM-L6-v2") gives k=384 and is small
enough to run on CPU.
"""

from __future__ import annotations

import os

# Force the PyTorch backend in transformers. Some machines have TF installed
# but built for AVX, which aborts (SIGABRT) on import. Set BEFORE importing
# transformers.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

from typing import Iterable, List

import torch
from torch import Tensor
from transformers import AutoModel, AutoTokenizer


def _mean_pool(last_hidden: Tensor, attention_mask: Tensor) -> Tensor:
    # Mask out padding then average over the sequence dimension.
    mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
    summed = (last_hidden * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


class LMEmbedder:
    """Wraps a pretrained transformer to produce phi(d) and g(r).

    The encoder is frozen by default: we only treat it as a feature
    extractor. The variational head (mu_t, Sigma_t) is the only learned
    component during sequential online updates.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str | None = None,
        normalize: bool = True,
        max_length: int = 128,
    ) -> None:
        self.device = torch.device(device) if device else torch.device("cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.normalize = normalize
        self.max_length = max_length
        # Embedding dimension k, exposed for downstream modules.
        self.dim: int = int(self.model.config.hidden_size)

    @torch.no_grad()
    def encode(self, texts: Iterable[str], batch_size: int = 32) -> Tensor:
        """Encode a list of strings into a (N, k) tensor.

        Used for both item embeddings phi(d) and feedback embeddings g(r).
        """
        texts = list(texts)
        out: List[Tensor] = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            tok = self.tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            hidden = self.model(**tok).last_hidden_state
            pooled = _mean_pool(hidden, tok["attention_mask"])
            if self.normalize:
                # L2-normalising keeps theta^T phi in a bounded range, which
                # stabilises the logistic / softmax likelihoods below.
                pooled = torch.nn.functional.normalize(pooled, dim=-1)
            out.append(pooled.cpu())
        return torch.cat(out, dim=0)
