"""v2 (belief-scratchpad) student training = the frozen v1 trainer (training/train_sft.py, imported unchanged) with
two attribute patches applied before it runs: the dataset loader accepts schema ``circuit_sft_v2`` (same 40-message
layout) and the masking check accepts a final assistant message of the form <belief>...</belief>\n<guess>...</guess>.
Everything else (LoRA recipe, assistant-only loss, frozen-hash verification against the config's frozen_sha256,
no packing, no rebalancing, seed 0) is the v1 code path.

    torchrun --standalone --nproc_per_node=2 training/train_sft_v2.py --config training/configs/elbo_eig_v2_llama31_8b_lora_seed0.yaml
"""

from __future__ import annotations

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)

import assistant_masking  # noqa: E402
import dataset  # noqa: E402

V2_SCHEMA = "circuit_sft_v2"
_FINAL_V2_RE = re.compile(r"^<belief>[^<]*</belief>\n<guess>[01]{24}</guess>$")
_check_mask_v1 = assistant_masking.check_mask


def check_mask_v2(tokenizer, messages, feats):
    """v1 checks; the final-guess check additionally accepts belief + newline + guess (v2 final turn)."""
    chk = _check_mask_v1(tokenizer, messages, feats)
    assistant = [m["content"] for m in messages if m["role"] == "assistant"]
    sup = assistant_masking.supervised_text(tokenizer, feats["input_ids"], feats["labels"])
    eos = tokenizer.eos_token
    stripped = [s[: -len(eos)] if s.endswith(eos) else s for s in sup]
    if not chk["assistant_final_guess_supervised"] and stripped and stripped[-1] == assistant[-1] and _FINAL_V2_RE.match(assistant[-1]):
        chk["assistant_final_guess_supervised"] = True
    return chk


def apply_patches() -> None:
    dataset.SFT_SCHEMA = V2_SCHEMA
    assistant_masking.check_mask = check_mask_v2


apply_patches()

if __name__ == "__main__":
    from train_sft import main  # noqa: E402  (imports dataset.load_sft_rows, which reads the patched module global)
    sys.exit(main())
