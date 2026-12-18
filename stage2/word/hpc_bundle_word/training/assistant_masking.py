"""Deterministic assistant-only label masking for chat SFT (circuit Job D1 plan sections 9-11; movie plan section 17;
word plan D7).  Ported verbatim from stage2/movie/hpc_bundle_movie/training/assistant_masking.py; only the task-specific
assertions of ``check_mask`` changed: every assistant turn is <candidates>...</candidates>\n<attempt>WORD</attempt>
(scratchpad) or <attempt>WORD</attempt> (action-only); the environment messages are five colour names or the invalid-
attempt string.  The Word Guess transcript has NO system message (the official instruction is the first user message).

The Llama-3.1 chat template has no ``{% generation %}`` tags, so the tokenizer
cannot return an assistant mask.  We build labels ourselves, per message:

    render(messages[:i+1]) is a prefix of render(messages[:i+2])   (verified)

so the rendered text of message i is the difference between consecutive prefix
renderings.  For an assistant message that span is

    <|start_header_id|>assistant<|end_header_id|>\n\n{content}<|eot_id|>

and we supervise ``{content}<|eot_id|>`` only (the model must learn to emit
the answer and to stop); the header, every system/user span and padding get
label -100.  Segments are tokenized separately and the concatenation is
asserted equal to tokenizing the whole rendered text, so the mask is exact.

2026-11-10 (rebuttal, second backbone): the assistant-header boundary and the header markers now come from
``backbones.family_spec(tokenizer)`` -- Llama-3 (``<|end_header_id|>\\n\\n``, unchanged behaviour) or the fixed Qwen3
ChatML template (``<think>\\n\\n</think>\\n\\n``; supervised span ``{content}<|im_end|>``).  For a Llama tokenizer every
function returns exactly what it returned before (regression-checked against assistant_masking.py.bak_pre_rebuttal_20261110).
"""

from __future__ import annotations

import os
import re
import sys
from typing import Dict, List, Sequence, Tuple

_BUNDLE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if _BUNDLE not in sys.path:
    sys.path.insert(0, _BUNDLE)
from backbones import family_spec  # noqa: E402

IGNORE_INDEX = -100
ASSISTANT_HEADER_END = "<|end_header_id|>\n\n"       # Llama-3 value, kept for callers that import the constant

# task-specific constants used by check_mask only (must equal stage2_word_guess.sft_format; asserted by training/tests)
QUERY_TAG_PREFIX = "<attempt>"
FINAL_TAG_PREFIX = "<attempt>"
SCRATCHPAD_TAG_PREFIX = "<candidates>"     # D5: candidate scratchpad before the action tag
SCRATCHPAD_TAG_PREFIXES = ("<candidates>", "<feedback>")   # v1 candidates line / v2 letter-level scratchpad (feedback, check, candidates)
INVALID_FEEDBACK = "Invalid attempt: guess a word from the vocabulary."
ENVIRONMENT_ANSWERS: Tuple[str, ...] = (INVALID_FEEDBACK,)
_FEEDBACK_RE = re.compile(r"^(?:grey|yellow|green)(?:, (?:grey|yellow|green)){4}$")


def is_environment_text(s: str) -> bool:
    return s in ENVIRONMENT_ANSWERS or bool(_FEEDBACK_RE.match(s.strip()))


def render(tokenizer, messages: List[dict], add_generation_prompt: bool = False) -> str:
    return tokenizer.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=add_generation_prompt)


def message_spans(tokenizer, messages: List[dict]) -> List[Tuple[str, str, str]]:
    """[(role, header_text, body_text)] per message; header+body == rendered span."""
    spans = []
    prev = ""
    header_end = family_spec(tokenizer)["assistant_header_end"]
    for i in range(len(messages)):
        cur = render(tokenizer, messages[: i + 1])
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


def build_input_and_labels(tokenizer, messages: List[dict], supervise_eot: bool = True) -> Dict[str, list]:
    """input_ids / labels / attention_mask for one dialogue (no padding, no truncation).

    ``segments`` lists (role, supervised: bool, n_tokens, text) for inspection."""
    ids: List[int] = []
    labels: List[int] = []
    segments = []
    for role, header, body in message_spans(tokenizer, messages):
        h = tokenizer(header, add_special_tokens=False)["input_ids"]
        ids += h
        labels += [IGNORE_INDEX] * len(h)
        segments.append((role, False, len(h), header))
        if body:
            b = tokenizer(body, add_special_tokens=False)["input_ids"]
            if not supervise_eot and body.endswith(tokenizer.eos_token):
                n_sup = len(tokenizer(body[: -len(tokenizer.eos_token)], add_special_tokens=False)["input_ids"])
                lab = b[:n_sup] + [IGNORE_INDEX] * (len(b) - n_sup)
            else:
                lab = list(b)
            ids += b
            labels += lab
            segments.append((role, True, len(b), body))
    full = tokenizer(render(tokenizer, messages), add_special_tokens=False)["input_ids"]
    if full != ids:
        raise RuntimeError("segment tokenization differs from whole-text tokenization")
    return {"input_ids": ids, "labels": labels, "attention_mask": [1] * len(ids), "segments": segments}


def supervised_text(tokenizer, input_ids: List[int], labels: List[int]) -> List[str]:
    """Decoded contiguous supervised spans (for reports / tests)."""
    out, cur = [], []
    for t, l in zip(input_ids, labels):
        if l != IGNORE_INDEX:
            cur.append(t)
        elif cur:
            out.append(tokenizer.decode(cur))
            cur = []
    if cur:
        out.append(tokenizer.decode(cur))
    return out


def check_mask(tokenizer, messages: List[dict], feats: Dict[str, list],
               environment_answers: Sequence[str] = ENVIRONMENT_ANSWERS) -> Dict[str, bool]:
    """Hard assertions of circuit plan section 11 for one dialogue (movie tags); returns the check dict."""
    ids, labels = feats["input_ids"], feats["labels"]
    assert len(ids) == len(labels)
    sup = supervised_text(tokenizer, ids, labels)
    assistant = [m["content"] for m in messages if m["role"] == "assistant"]
    non_assistant = [m["content"] for m in messages if m["role"] != "assistant"]
    eos = tokenizer.eos_token
    markers = family_spec(tokenizer)["header_markers"]
    stripped = [s[: -len(eos)] if s.endswith(eos) else s for s in sup]
    checks = {
        "any_supervised": any(l != IGNORE_INDEX for l in labels),
        "supervised_spans_equal_assistant_messages": stripped == assistant,
        "no_system_tokens_supervised": all(seg[1] is False for seg in feats["segments"] if seg[0] == "system"),
        "no_user_tokens_supervised": all(seg[1] is False for seg in feats["segments"] if seg[0] == "user"),
        # v1: the assistant message IS the tag; v2 (belief scratchpad): a leading <belief>...</belief> precedes the tag
        "assistant_question_content_supervised": all(a in stripped and (a.startswith(QUERY_TAG_PREFIX)
                                                     or (a.startswith(SCRATCHPAD_TAG_PREFIXES) and QUERY_TAG_PREFIX in a))
                                                     for a in assistant[:-1]),
        "assistant_final_recommendation_supervised": stripped[-1] == assistant[-1]
                                                     and (assistant[-1].startswith(FINAL_TAG_PREFIX)
                                                          or (assistant[-1].startswith(SCRATCHPAD_TAG_PREFIXES) and FINAL_TAG_PREFIX in assistant[-1])),
        "no_environment_answer_supervised": all(s not in environment_answers and not is_environment_text(s) for s in stripped),
        "no_user_message_text_supervised": all(u not in stripped for u in non_assistant),
        "header_not_supervised": all(not any(mk in s for mk in markers) for s in sup),
    }
    return checks
