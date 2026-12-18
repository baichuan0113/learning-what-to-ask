"""CPU tests of the word training package (no frozen data needed; the tokenizer is loaded from MTP_BASE_MODEL / the HF cache
when available, otherwise the tokenizer tests are skipped)."""

import glob
import json
import os

import pytest
import yaml

from assistant_masking import (ENVIRONMENT_ANSWERS, FINAL_TAG_PREFIX, INVALID_FEEDBACK, QUERY_TAG_PREFIX, SCRATCHPAD_TAG_PREFIX,
                               SCRATCHPAD_TAG_PREFIXES, build_input_and_labels, check_mask, is_environment_text)
from dataset import load_sft_rows, vocab_from_instruction
from stage2_word_guess import sft_format as sf
from stage2_word_guess import sft_format_v2 as v2
from stage2_word_guess.common import DEFAULT_BASE_MODEL, base_model_ref
from validate_training_setup import ALLOWED_CONFIG_DIFF, ANCHOR_CONFIG, config_diff, known_backbone

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_DIR = os.path.join(HERE, "..", "configs")
VOCAB = [w.strip().upper() for w in ("radon retro frost awful chile shirt shove covey light chase plain guise where repel bravo great dummy plaid sniff utile "
                                     "palsy sandy slice crane about their which there other shall these would could every these2 world still might never after").split()]
VOCAB = [w if w != "THESE2" else "SOUTH" for w in VOCAB]
assert len(VOCAB) == 40 and len(set(VOCAB)) == 40


def _tok():
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(base_model_ref(DEFAULT_BASE_MODEL), local_files_only=True)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"tokenizer unavailable: {e!r}")


def _dialogue(variant="scratchpad"):
    turns = [{"candidates_before": list(range(40)), "guess": "SLICE", "feedback_text": "grey, grey, grey, grey, green", "solved": False},
             {"candidates_before": [0, 3, 12], "guess": "RADON", "feedback_text": "green, green, green, green, green", "solved": True}]
    if variant == v2.VARIANT_V2:
        return v2.build_messages_v2(VOCAB, turns)
    return sf.build_messages(VOCAB, turns, variant)


def test_tag_constants_match_sft_format():
    assert QUERY_TAG_PREFIX == FINAL_TAG_PREFIX == f"<{sf.ATTEMPT_TAG}>"
    assert SCRATCHPAD_TAG_PREFIX == f"<{sf.CANDIDATES_TAG}>"
    assert SCRATCHPAD_TAG_PREFIXES == (f"<{sf.CANDIDATES_TAG}>", f"<{v2.FEEDBACK_TAG}>") == v2.SCRATCHPAD_TAG_PREFIXES_V2[::-1]
    assert _dialogue(v2.VARIANT_V2)[3]["content"].startswith(SCRATCHPAD_TAG_PREFIXES) and _dialogue(v2.VARIANT_V2)[1]["content"].startswith(SCRATCHPAD_TAG_PREFIXES)
    assert INVALID_FEEDBACK == sf.INVALID_FEEDBACK and INVALID_FEEDBACK in ENVIRONMENT_ANSWERS
    assert is_environment_text("green, grey, grey, grey, yellow") and not is_environment_text("<attempt>RADON</attempt>")


@pytest.mark.parametrize("variant", ["scratchpad", "action_only", "scratchpad_v2"])
def test_masking_supervises_assistant_turns_only(variant):
    tok = _tok()
    tok.pad_token = "<|finetune_right_pad_id|>"
    msgs = _dialogue(variant)
    f = build_input_and_labels(tok, msgs, supervise_eot=True)
    chk = check_mask(tok, msgs, f)
    assert all(chk.values()), chk
    n_sup = sum(l != -100 for l in f["labels"])
    assert 0 < n_sup < (len(f["labels"]) if variant == v2.VARIANT_V2 else len(f["labels"]) / 2)   # v2 assistant turns are long (check line)


def test_vocab_recovered_from_instruction():
    msgs = _dialogue()
    assert vocab_from_instruction(msgs[0]["content"]) == VOCAB


def test_dataset_loader_checks_schema_and_message_parity(tmp_path):
    msgs = _dialogue()
    good = {"schema_version": sf.SFT_SCHEMA_VERSION, "n_attempts": 2, "n_messages": 4, "episode_id": "x", "messages": msgs}
    p = tmp_path / "train.jsonl"
    p.write_text(json.dumps(good) + "\n")
    assert len(load_sft_rows(str(p))) == 1
    good_v2 = dict(good, schema_version=v2.SFT_SCHEMA_VERSION_V2, messages=_dialogue(v2.VARIANT_V2))
    p.write_text(json.dumps(good_v2) + "\n")
    assert len(load_sft_rows(str(p))) == 1
    bad = dict(good, schema_version="movie_sft_v1")
    p.write_text(json.dumps(bad) + "\n")
    with pytest.raises(ValueError):
        load_sft_rows(str(p))
    bad = dict(good, n_attempts=3)
    p.write_text(json.dumps(bad) + "\n")
    with pytest.raises(ValueError):
        load_sft_rows(str(p))


PAPER_CONFIG_SUFFIX = "_llama31_8b_lora_seed0.yaml"      # the paper's frozen seed-0 Llama-3.1-8B configs
REBUTTAL_KEYS = {"model_name_or_path", "chat_template", "pad_token", "training_seed", "data_seed"}   # 2026-11-10 rebuttal: second backbone / seed replicates


def test_configs_differ_from_anchor_only_in_allowed_keys():
    anchor = yaml.safe_load(open(ANCHOR_CONFIG))
    cfgs = sorted(glob.glob(os.path.join(CONFIG_DIR, "*.yaml")))
    paper = [c for c in cfgs if c.endswith(PAPER_CONFIG_SUFFIX)]
    assert len(paper) == 9                                            # 4 v1 (3 scratchpad + action-only) + 3 v2 letter-scratchpad + 2 job-3 action-only
    n_v2 = 0
    for c in cfgs:
        cfg = yaml.safe_load(open(c))
        rebuttal = c not in paper                                     # generated by stage2/rebuttal/make_configs.py: other backbone and/or seed
        assert config_diff(anchor, cfg) <= ALLOWED_CONFIG_DIFF, c
        assert cfg["expected_num_gpus"] == 2
        assert cfg["teacher"] in cfg["train_file"] and f"/{cfg['dataset']}/" in cfg["train_file"]
        assert "official" not in cfg["train_file"]
        assert known_backbone(cfg) and cfg["training_seed"] == cfg["data_seed"], c     # same predicates as the training preflight
        if rebuttal:
            assert c.endswith(f"_lora_seed{cfg['training_seed']}.yaml"), c
            assert (cfg["model_name_or_path"], cfg["training_seed"]) != (anchor["model_name_or_path"], anchor["training_seed"]), c   # not a copy of a paper run
        else:
            assert not (config_diff(anchor, cfg) & REBUTTAL_KEYS), c                    # the paper's configs keep the paper's backbone and seed
        if cfg.get("variant") == v2.VARIANT_V2:
            if not rebuttal:
                n_v2 += 1
            assert cfg["max_seq_length"] == 4096 and "/word_sft_v2/" in cfg["train_file"] and "word_sft_v2" in cfg["frozen_sha256"]
            assert int(cfg["post_training"]["max_new_tokens"]) >= 1024 and "_v2_" in cfg["output_dir"] and "_v2_" in os.path.basename(c)
        else:
            assert cfg["max_seq_length"] == 2048 and "/word_sft_v1/" in cfg["train_file"] and "word_pre_job_d_v1" in cfg["frozen_sha256"]
            assert int(cfg["post_training"]["max_new_tokens"]) == 256
            allowed_v1 = {"experiment_name", "teacher", "dataset", "variant", "train_file", "val_file", "output_dir"}
            if "word_pre_job_d_v1" in cfg["frozen_manifest"] and "word_pre_job_d_v1" in cfg["frozen_sha256"]:
                allowed_v1 |= {"frozen_manifest", "frozen_sha256"}          # job-3 action-only students read the v1-family freeze word_pre_job_d_v1_action_only
            if rebuttal:
                allowed_v1 |= REBUTTAL_KEYS
            assert config_diff(anchor, cfg) <= allowed_v1, c
    assert n_v2 == 3                                                      # the paper's three v2 configs (rebuttal v2 configs are counted above)
