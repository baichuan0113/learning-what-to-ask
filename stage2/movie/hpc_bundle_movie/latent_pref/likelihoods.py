"""Steps 2 and 3: response likelihoods log p(y_t | theta_t).

Each function returns a *log-likelihood* tensor compatible with
autograd, so it can be plugged directly into the ELBO of Step 4.

Paper formulas:
    Pairwise (3.1):  p(y=1 | theta) = sigmoid(theta^T (phi_i - phi_j))
    Listwise (3.1):  p(y=i | theta) = softmax_i(theta^T phi)
    Textual  (3.2):  p(r | theta)   proportional to exp(theta^T g(r))
"""

from __future__ import annotations

import torch
from torch import Tensor
import torch.nn.functional as F


def pairwise_log_likelihood(
    theta: Tensor,
    phi_chosen: Tensor,
    phi_rejected: Tensor,
) -> Tensor:
    """log p(y_t = "i preferred over j" | theta_t).

    theta:          (..., k)
    phi_chosen:     (k,) embedding of the chosen item i
    phi_rejected:   (k,) embedding of the rejected item j

    Broadcasting allows ``theta`` to carry a leading sample dimension
    from the variational reparameterization trick.
    """
    diff = phi_chosen - phi_rejected            # (k,)
    logits = (theta * diff).sum(dim=-1)          # (...,)
    # log sigmoid is numerically safer than log(sigmoid(x)).
    return F.logsigmoid(logits)


def pointwise_log_likelihood(
    theta: Tensor,
    phi: Tensor,
    y: int,
) -> Tensor:
    """log p(y | theta) for a single item labelled y in {0, 1}.

    p(y=1 | theta) = sigmoid(theta^T phi). This is the single-item sibling of
    ``pairwise_log_likelihood`` (which compares two items); it is the natural
    channel for binary-feedback tasks such as hidden-rule discovery, where a
    proposed point x is labelled YES/NO by the hidden rule.

    theta: (..., k)   phi: (k,)   y: 0 or 1.
    """
    logit = (theta * phi).sum(dim=-1)            # theta^T phi, (...,)
    sign = 1.0 if int(y) == 1 else -1.0          # log p(y) = logsigmoid(sign*logit)
    return F.logsigmoid(sign * logit)


def listwise_log_likelihood(
    theta: Tensor,
    candidate_phis: Tensor,
    chosen_index: int,
) -> Tensor:
    """log p(y_t = i | theta_t) for selection from a candidate set C_t.

    theta:           (..., k)
    candidate_phis:  (|C_t|, k)
    chosen_index:    integer in [0, |C_t|)

    The denominator sums exp(theta^T phi_j) over every j in C_t.
    """
    if not 0 <= chosen_index < candidate_phis.size(0):
        raise IndexError(
            f"chosen_index {chosen_index} out of range for candidate set "
            f"of size {candidate_phis.size(0)}"
        )
    # logits: (..., |C_t|)
    logits = theta @ candidate_phis.T
    log_probs = F.log_softmax(logits, dim=-1)
    return log_probs[..., chosen_index]


def textual_log_likelihood(
    theta: Tensor,
    feedback_embedding: Tensor,
    partition_terms: Tensor | None = None,
) -> Tensor:
    """log p(r_t | theta_t) for free-form textual feedback.

    The model is p(r | theta) propto exp(theta^T g(r)). When
    ``partition_terms`` is None we use the unnormalised log-density
    theta^T g(r) -- this is sufficient for posterior updates because
    the partition function does not depend on theta when r is observed
    *after* the model decides to elicit it (and is therefore absorbed
    into the ELBO constant).

    If you do want a properly normalised likelihood across a discrete
    set of possible responses, pass ``partition_terms``: a tensor of
    embeddings g(r') for r' in the candidate response set; the log
    normaliser logsumexp(theta^T g(r')) is then subtracted.
    """
    score = (theta * feedback_embedding).sum(dim=-1)
    if partition_terms is None:
        return score
    log_z = torch.logsumexp(theta @ partition_terms.T, dim=-1)
    return score - log_z
