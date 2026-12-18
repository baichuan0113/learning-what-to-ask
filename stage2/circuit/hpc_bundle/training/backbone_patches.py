"""Second-backbone support for the circuit trainer WITHOUT editing the frozen modules (2026-11-10, rebuttal).

``training/assistant_masking.py``, ``training/train_sft.py`` and ``training/dataset.py`` are pinned by
``data/circuit_decoding/frozen/circuit_70b_teacher_sft_v1_sha256.txt`` (the 70B-teacher provenance chain), so they stay
byte-identical.  This module installs, at import time of a ``*_mb.py`` entry point, the same behaviour the movie and word
bundles got by editing their (unpinned) files:

1. ``assistant_masking.message_spans`` -> the assistant header boundary and header markers come from
   ``backbones.family_spec(tokenizer)`` (Llama-3: ``<|end_header_id|>\\n\\n`` -- unchanged behaviour; Qwen3 fixed ChatML:
   ``<think>\\n\\n</think>\\n\\n``), and ``assistant_masking.check_mask`` checks both families' header markers.
   ``build_input_and_labels`` and ``supervised_text`` look these up at call time, so they are covered too.
2. ``transformers.AutoTokenizer.from_pretrained`` -> after loading, ``backbones.configure_tokenizer`` applies the training
   config's ``chat_template`` / ``pad_token`` (so the custom template is active for tokenization, masking and
   ``tok.save_pretrained`` of the training tokenizer).  ``train_sft.main`` then sets the same pad token again (idempotent).
3. After ``train_sft.main`` returns, ``metrics.json`` gains ``chat_template`` and ``tokenizer`` (backbones.describe).

For a Llama tokenizer with ``chat_template: model_default`` every patched function returns exactly what the frozen module
returns (regression-checked by stage2/rebuttal checks and the training preflight).

Usage: ``import backbone_patches; backbone_patches.apply(cfg)`` BEFORE importing train_sft / train_sft_v2 /
validate_training_setup / post_train_checks (they bind names from assistant_masking at import time).
"""

from __future__ import annotations

import json
import os
import sys
from typing import Dict, List, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)

import assistant_masking  # noqa: E402  (frozen module; patched in place below)
from backbones import configure_tokenizer, describe, family_spec  # noqa: E402

_APPLIED: Dict[str, object] = {}


def message_spans_mb(tokenizer, messages: List[dict]) -> List[Tuple[str, str, str]]:
    """[(role, header_text, body_text)] per message; header+body == rendered span (family-aware header boundary)."""
    header_end = family_spec(tokenizer)["assistant_header_end"]
    spans = []
    prev = ""
    for i in range(len(messages)):
        cur = assistant_masking.render(tokenizer, messages[: i + 1])
        if not cur.startswith(prev):
            raise RuntimeError(f"chat template violates the prefix property at message {i}")
        span = cur[len(prev):]
        role = messages[i]["role"]
        if role == "assistant":
            k = span.index(header_end) + len(header_end)
            header, body = span[:k], span[k:]
            assert body.startswith(messages[i]["content"]), (body, messages[i]["content"])
        else:
            header, body = span, ""
        spans.append((role, header, body))
        prev = cur
    return spans


def make_check_mask_mb(orig_check_mask):
    def check_mask_mb(tokenizer, messages, feats):
        chk = orig_check_mask(tokenizer, messages, feats)
        markers = family_spec(tokenizer)["header_markers"]
        sup = assistant_masking.supervised_text(tokenizer, feats["input_ids"], feats["labels"])
        chk["header_not_supervised"] = all(not any(mk in s for mk in markers) for s in sup)
        return chk
    check_mask_mb.__wrapped_original__ = orig_check_mask
    return check_mask_mb


def install_tokenizer_hook(chat_template: str, pad_token: str):
    """transformers.AutoTokenizer.from_pretrained -> configure_tokenizer(result, chat_template, pad_token).  Installed once per
    process; every later load (base tokenizer in train_sft.main, the saved training tokenizer in post_train_checks) goes through
    it, and re-applying the same template / pad token is idempotent."""
    import transformers
    if _APPLIED.get("tok_hook"):
        assert _APPLIED["chat_template"] == chat_template and _APPLIED["pad_token"] == pad_token, "tokenizer hook already installed with other values"
        return
    orig = transformers.AutoTokenizer.from_pretrained          # bound classmethod of AutoTokenizer

    def from_pretrained_mb(*a, **k):
        return configure_tokenizer(orig(*a, **k), chat_template, pad_token)

    transformers.AutoTokenizer.from_pretrained = staticmethod(from_pretrained_mb)
    _APPLIED.update(tok_hook=True, chat_template=chat_template, pad_token=pad_token)


def apply(cfg: dict) -> dict:
    """Install the masking patches and the tokenizer hook for this training config.  Returns what was applied."""
    if not _APPLIED.get("masking"):
        assistant_masking.message_spans = message_spans_mb
        assistant_masking.check_mask = make_check_mask_mb(assistant_masking.check_mask)
        _APPLIED["masking"] = True
    install_tokenizer_hook(cfg.get("chat_template", "model_default"), cfg["pad_token"])
    return dict(_APPLIED)


def augment_metrics(cfg: dict, resolve) -> None:
    """Add chat_template + tokenizer description to <output_dir>/metrics.json (rank 0 only, after training)."""
    if int(os.environ.get("RANK", "0")) != 0:
        return
    out = resolve(cfg["output_dir"])
    mp = os.path.join(out, "metrics.json")
    tp = os.path.join(out, "tokenizer")
    if not (os.path.exists(mp) and os.path.isdir(tp)):
        return
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tp)          # the saved training tokenizer (hook re-applies the same template/pad)
    m = json.load(open(mp))
    m["chat_template"] = cfg.get("chat_template", "model_default")
    m["tokenizer"] = describe(tok)
    m["backbone_patches"] = "training/backbone_patches.py (frozen train_sft.py / assistant_masking.py unchanged)"
    with open(mp, "w") as f:
        json.dump(m, f, indent=1)
    print(f"metrics.json augmented: chat_template={m['chat_template']} tokenizer={m['tokenizer']}", flush=True)
