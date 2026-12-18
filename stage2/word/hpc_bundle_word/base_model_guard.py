"""MTP_BASE_MODEL consistency guard for the Word Guess bundle (2026-11-10, rebuttal: second student backbone Qwen3-8B).

``stage2_word_guess.common.base_model_ref`` lets the environment variable MTP_BASE_MODEL override the config's model
reference (meant for a local directory holding the SAME checkpoint on a collaborator's cluster).  collab/cluster_config.sh
exports a Llama-3.1-8B-Instruct default for it, which would silently train or evaluate a Qwen3 config on Llama weights.
common.py is pinned by the frozen hash lists, so the guard lives here and is called by the trainer, the training preflight,
the post-training smoke, the evaluator's model loader (``model_ref_of``) and the evaluation preflight:

* the resolved reference is logged / reported together with the config value and the environment variable;
* if MTP_BASE_MODEL is set and differs from the config value, the call FAILS unless MTP_ALLOW_BASE_MODEL_OVERRIDE=1 is
  exported (the explicit "local copy of the same checkpoint" case; whoever exports it takes responsibility).

MTP_BASE_MODEL unset, or equal to the config value, changes nothing (the paper's Llama runs behave exactly as before).
"""

from __future__ import annotations

import os
import sys
from typing import Callable, Optional, Tuple

_BUNDLE = os.path.dirname(os.path.abspath(__file__))
if _BUNDLE not in sys.path:
    sys.path.insert(0, _BUNDLE)
from stage2_word_guess.common import base_model_ref  # noqa: E402  (pinned module, unchanged)

ENV_VAR = "MTP_BASE_MODEL"
OVERRIDE_VAR = "MTP_ALLOW_BASE_MODEL_OVERRIDE"


def base_model_guard_status(config_value: str) -> Tuple[bool, str, str]:
    """(ok, detail, resolved_ref) without raising -- for the preflights' PASS/FAIL tables."""
    env = os.environ.get(ENV_VAR, "").strip()
    allow = os.environ.get(OVERRIDE_VAR, "").strip() == "1"
    ref = base_model_ref(config_value)
    if not env:
        return True, f"resolved {ref} (config {config_value}; {ENV_VAR} unset)", ref
    if env == config_value:
        return True, f"resolved {ref} (config {config_value}; {ENV_VAR} equals the config value)", ref
    if allow:
        return True, f"resolved {ref} (config {config_value}; {ENV_VAR}={env} differs, accepted because {OVERRIDE_VAR}=1)", ref
    return False, (f"{ENV_VAR}={env!r} differs from the config's model {config_value!r}: unset it, set it to the config value, "
                   f"or export {OVERRIDE_VAR}=1 only when it is a local copy of the SAME checkpoint"), ref


def checked_base_model_ref(config_value: str, log: Optional[Callable[[str], None]] = print, what: str = "base model") -> str:
    """base_model_ref(config_value), logged; raises RuntimeError on an unapproved MTP_BASE_MODEL override."""
    ok, detail, ref = base_model_guard_status(config_value)
    if log is not None:
        log(f"{what} reference: {detail}")
    if not ok:
        raise RuntimeError(f"STOP: {detail}")
    return ref
