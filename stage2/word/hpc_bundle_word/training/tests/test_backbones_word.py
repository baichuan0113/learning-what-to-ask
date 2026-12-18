"""Second-backbone checks (2026-11-10 rebuttal): the Llama path of the patched masking module is byte-identical to the
pre-rebuttal module, the fixed Qwen3 ChatML template satisfies the per-turn invariants together with this bundle's check_mask,
the saved tokenizer round-trips, and the MTP_BASE_MODEL guard behaves (tokenizer tests skip when a tokenizer is not cached)."""

import importlib.util
import os
from importlib.machinery import SourceFileLoader

import pytest

import backbones
from assistant_masking import build_input_and_labels, check_mask
from base_model_guard import base_model_guard_status, checked_base_model_ref
from stage2_word_guess import sft_format as sf
from stage2_word_guess import sft_format_v2 as v2

HERE = os.path.dirname(os.path.abspath(__file__))
BACKUP = os.path.join(HERE, "..", "assistant_masking.py.bak_pre_rebuttal_20261110")
VOCAB = [w.strip().upper() for w in ("radon retro frost awful chile shirt shove covey light chase plain guise where repel bravo great dummy plaid sniff utile "
                                     "palsy sandy slice crane about their which there other shall these would could every south world still might never after").split()]
assert len(VOCAB) == 40 and len(set(VOCAB)) == 40
VARIANTS = ["scratchpad", "action_only", v2.VARIANT_V2]
QWEN_GEN_SUFFIX = "\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def _dialogue(variant):
    turns = [{"candidates_before": list(range(40)), "guess": "SLICE", "feedback_text": "grey, grey, grey, grey, green", "solved": False},
             {"candidates_before": [0, 3, 12], "guess": "RADON", "feedback_text": "green, green, green, green, green", "solved": True}]
    return v2.build_messages_v2(VOCAB, turns) if variant == v2.VARIANT_V2 else sf.build_messages(VOCAB, turns, variant)


def _tok(ref, chat_template, pad):
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(ref, local_files_only=True)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"tokenizer {ref} unavailable: {e!r}")
    return backbones.configure_tokenizer(tok, chat_template, pad, "right")


def _load(name, path):
    loader = SourceFileLoader(name, path)
    spec = importlib.util.spec_from_loader(name, loader)
    m = importlib.util.module_from_spec(spec)
    loader.exec_module(m)
    return m


@pytest.mark.parametrize("variant", VARIANTS)
def test_llama_path_identical_to_pre_rebuttal_module(variant):
    if not os.path.exists(BACKUP):
        pytest.skip("pre-rebuttal backup module not present")
    tok = _tok("meta-llama/Llama-3.1-8B-Instruct", "model_default", "<|finetune_right_pad_id|>")
    old = _load("old_assistant_masking_word", BACKUP)
    msgs = _dialogue(variant)
    for sup in (True, False):
        a, b = old.build_input_and_labels(tok, msgs, sup), build_input_and_labels(tok, msgs, sup)
        assert a == b, variant                                          # input_ids, labels, attention_mask, segments
        assert old.check_mask(tok, msgs, a) == check_mask(tok, msgs, b)
    assert backbones.template_family(tok) == "llama3" and backbones.generation_prompt_suffix(tok) == "<|start_header_id|>assistant<|end_header_id|>\n\n"


@pytest.mark.parametrize("variant", VARIANTS)
def test_qwen3_fixed_template_masks_and_prompts_consistently(variant):
    tok = _tok("Qwen/Qwen3-8B", "qwen3_nothink_chatml", "<|endoftext|>")
    assert tok.pad_token == "<|endoftext|>" and tok.eos_token == "<|im_end|>" and tok.pad_token_id != tok.eos_token_id
    msgs = _dialogue(variant)
    sc = backbones.self_check(tok, msgs)
    assert sc["think_block_on_every_assistant_turn"] and sc["n_assistant_turns"] == 2
    f = build_input_and_labels(tok, msgs, True)
    chk = check_mask(tok, msgs, f)
    assert all(chk.values()), chk
    assert backbones.generation_prompt_suffix(tok) == QWEN_GEN_SUFFIX
    rendered = tok.apply_chat_template(msgs, tokenize=False)
    assert "<|im_start|>system" not in rendered and rendered.startswith("<|im_start|>user\n")   # Word Guess has no system message


def test_qwen3_tokenizer_round_trip_keeps_template_pad_eos(tmp_path):
    tok = _tok("Qwen/Qwen3-8B", "qwen3_nothink_chatml", "<|endoftext|>")
    tok.save_pretrained(str(tmp_path))
    from transformers import AutoTokenizer
    tok2 = AutoTokenizer.from_pretrained(str(tmp_path))
    assert tok2.chat_template == tok.chat_template == backbones.TEMPLATES["qwen3_nothink_chatml"]
    assert (tok2.pad_token, tok2.pad_token_id, tok2.eos_token, tok2.eos_token_id) == (tok.pad_token, tok.pad_token_id, tok.eos_token, tok.eos_token_id)
    assert backbones.describe(tok2) == backbones.describe(tok)


def test_base_model_guard(monkeypatch):
    monkeypatch.delenv("MTP_BASE_MODEL", raising=False)
    monkeypatch.delenv("MTP_ALLOW_BASE_MODEL_OVERRIDE", raising=False)
    assert checked_base_model_ref("Qwen/Qwen3-8B", log=None) == "Qwen/Qwen3-8B"
    monkeypatch.setenv("MTP_BASE_MODEL", "Qwen/Qwen3-8B")
    assert base_model_guard_status("Qwen/Qwen3-8B")[0] and checked_base_model_ref("Qwen/Qwen3-8B", log=None) == "Qwen/Qwen3-8B"
    monkeypatch.setenv("MTP_BASE_MODEL", "meta-llama/Llama-3.1-8B-Instruct")          # collab/cluster_config.sh default vs a Qwen config
    assert base_model_guard_status("Qwen/Qwen3-8B")[0] is False
    with pytest.raises(RuntimeError, match="MTP_BASE_MODEL"):
        checked_base_model_ref("Qwen/Qwen3-8B", log=None)
    assert checked_base_model_ref("meta-llama/Llama-3.1-8B-Instruct", log=None) == "meta-llama/Llama-3.1-8B-Instruct"   # the paper's Llama configs: unchanged
    monkeypatch.setenv("MTP_ALLOW_BASE_MODEL_OVERRIDE", "1")
    assert checked_base_model_ref("Qwen/Qwen3-8B", log=None) == "meta-llama/Llama-3.1-8B-Instruct"
