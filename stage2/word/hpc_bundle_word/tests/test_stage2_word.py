"""CPU tests of the Stage-2 Word Guess data modules (pool, bank, teacher adapter + Stage-1 regression, traces, SFT format/compile).
    python -m pytest tests -q -p no:cacheprovider"""

import glob
import json
import os

import numpy as np
import pytest
import torch
import yaml

from stage2_word_guess import compile_sft as cs
from stage2_word_guess import master_traces as mt
from stage2_word_guess import sft_format as sf
from stage2_word_guess import stage1_regression as reg
from stage2_word_guess.common import BANK_DIR, BUNDLE, OFFICIAL_MANIFEST, SPLITS, TEACHERS, VOCAB_SIZE, sha256_file
from stage2_word_guess.episode_bank import load_bank, validate_bank
from stage2_word_guess.teacher_adapter import TEACHER_CONFIG, guess_sequence, rollout
from stage2_word_guess.word_pool import POOL_PATH, load_pool, official_words

BANK = load_bank()
POOL = load_pool(POOL_PATH)


def test_pool_excludes_every_official_word_and_is_pinned():
    off = set(official_words()["words"])
    assert len(off) == 400 and not (set(POOL["pool"]) & off)
    assert POOL["n_pool"] == 1933 and POOL["pool_source"] == "wordle_answers_minus_official"


def test_bank_invariants():
    s = validate_bank(BANK, POOL["pool"])
    assert s["n_rows"] == 4400 and s["n_vocab"] == 110 and s["rows_per_split"] == {"train": 3600, "val": 400, "synthetic_test": 400}


def test_instruction_template_and_prompt_hash_pinned_in_eval_configs():
    info = sf.template_info()
    assert sf.load_instruction().count("[VOCAB]") == 1
    assert info["instruction_file_sha256"] == sha256_file(os.path.join(BUNDLE, "data", "hf_snapshot", "word_guess", "instruction.txt"))
    man_sha = sha256_file(OFFICIAL_MANIFEST)
    for c in glob.glob(os.path.join(BUNDLE, "evaluation", "official", "configs", "*.yaml")):
        cfg = yaml.safe_load(open(c))
        assert cfg["expected_prompt_template_sha256"] == info["template_sha256"], c
        assert cfg["expected_manifest_file_sha256"] == man_sha, c


def test_sft_format_roundtrip_and_parsers():
    vocab = BANK[0]["wordle_vocab"]
    turns = [{"candidates_before": list(range(VOCAB_SIZE)), "guess": vocab[3], "feedback_text": "grey, grey, yellow, grey, green", "solved": False},
             {"candidates_before": [1, 5, 9], "guess": vocab[5], "feedback_text": "green, green, green, green, green", "solved": True}]
    msgs = sf.build_messages(vocab, turns)
    assert len(msgs) == sf.expected_message_count(2) == 4 and msgs[0]["content"].startswith("Let's play word guess.")
    assert "[" + ", ".join(vocab) + "]" in msgs[0]["content"]
    sp = sf.split_scratchpad(msgs[1]["content"])
    assert sf.parse_candidates(sp["candidates"]) == vocab and sf.parse_attempt(sp["action"]) == vocab[3]
    assert sf.parse_attempt("first <attempt>aaaaa</attempt> then <attempt>bbbbb</attempt>") == "BBBBB"
    with pytest.raises(ValueError):
        sf.parse_attempt("no tag")
    assert sf.split_scratchpad("text <candidates>A</candidates>")["candidates"] is None       # only a LEADING tag counts
    ao = sf.build_messages(vocab, turns, "action_only")
    assert ao[1]["content"] == sf.attempt_text(vocab[3])
    with pytest.raises(ValueError):
        sf.build_messages(vocab, [dict(turns[0], solved=False)])                                # final turn must solve


def test_teacher_adapter_replays_stage1_on_five_official_rows_without_global_rng():
    rows = json.load(open(OFFICIAL_MANIFEST))["rows"][:5]
    for method in TEACHERS:
        ref = reg.load_reference(method)
        for r in rows:
            np_state = np.random.get_state()[1].copy()
            torch.manual_seed(12345)
            tr = rollout(r["wordle_vocab"], r["secret_word"], method, r["episode_id"], 0, TEACHER_CONFIG)
            assert guess_sequence(tr) == [t["guess"] for t in ref[r["episode_id"]]["turns"]], (method, r["episode_id"])
            assert (np.random.get_state()[1] == np_state).all(), "adapter must not touch the global numpy RNG"
            torch.manual_seed(999)
            tr2 = rollout(r["wordle_vocab"], r["secret_word"], method, r["episode_id"], 0, TEACHER_CONFIG)
            assert guess_sequence(tr2) == guess_sequence(tr), "rollout must be independent of the global torch seed"
            for t in tr["turns"]:
                assert t["candidates_before"] == mt.consistent_set(r["wordle_vocab"], [(x["guess"], x["feedback_code"]) for x in tr["turns"] if x["turn"] < t["turn"]])


def test_traces_qc_and_sft_compile_on_one_vocabulary(tmp_path):
    sub = [r for r in BANK if r["vocab_idx"] in (0, 90, 100)][:40 * 3]
    tdir = str(tmp_path / "traces")
    for t in ("exact_eig",):                                          # fast teacher; the ELBO teachers are covered by the regression test
        for sp in SPLITS:
            mt.generate(sub, t, sp, workers=2, traces_dir=tdir, log=lambda *a: None)
    v = mt.validate_all(tdir, teachers=("exact_eig",), bank_rows=sub)
    assert v["status"] == "PASS", v["hard_fail"]
    s = v["teachers"]["exact_eig"]["train"]
    assert s["first_guess_identical_per_vocab"] and s["exact_eig_optimal_rate"] == 1.0 and s["max_attempts"] <= 6
    sdir = str(tmp_path / "sft")
    tpl = sf.template_info()["template_sha256"]
    recs = [cs.compile_record(tr, "scratchpad", tpl) for tr in mt.read_jsonl(mt.trace_path("exact_eig", "train", tdir))]
    assert all(r["n_messages"] == 2 * r["n_attempts"] for r in recs) and all(r["messages"][-1]["role"] == "assistant" for r in recs)
    secret_leaks = [r for r, tr in zip(recs, mt.read_jsonl(mt.trace_path("exact_eig", "train", tdir)))
                    if any(tr["secret_word"] in m["content"] for m in r["messages"][2::2])]
    assert not secret_leaks, "feedback messages must never contain a word"


# ----------------------------------------------------------------------------- v2 letter-level scratchpad
from stage2_word_guess import compile_sft_v2 as c2  # noqa: E402
from stage2_word_guess import sft_format_v2 as v2  # noqa: E402
from stage2_word_guess.common import TRACES_DIR, read_jsonl, write_jsonl  # noqa: E402
from stage1_word_guess.feedback import encode, wordle_feedback  # noqa: E402


def test_sft_format_v2_reasons_match_exact_rule_and_parsers_roundtrip():
    rng = np.random.default_rng(0)
    pool = POOL["pool"]
    for _ in range(500):
        secret, guess, word = (pool[int(i)] for i in rng.integers(0, len(pool), 3))
        fb = list(wordle_feedback(secret, guess))
        r = v2.check_reason(word, guess, fb)
        assert (r == "ok") == (encode(wordle_feedback(word, guess)) == encode(fb)), (secret, guess, word, r)
    dup = ["SASSY", "CLASS", "SPASM", "MASSY", "ASSAY", "BASIS", "SYSOP", "GLASS", "STAYS", "YEAST"]
    for s in dup:
        for g in dup:
            fb = list(wordle_feedback(s, g))
            for w in dup:
                assert (v2.check_reason(w, g, fb) == "ok") == (encode(wordle_feedback(w, g)) == encode(fb))
    vocab = BANK[0]["wordle_vocab"]
    fb1 = list(wordle_feedback(vocab[5], vocab[3]))
    ex = [w for w in vocab if encode(wordle_feedback(w, vocab[3])) == encode(fb1)]
    turns = [{"candidates_before": list(range(VOCAB_SIZE)), "guess": vocab[3], "feedback_text": sf.feedback_text(fb1), "solved": False},
             {"candidates_before": [vocab.index(w) for w in ex], "guess": vocab[5], "feedback_text": "green, green, green, green, green", "solved": True}]
    msgs = v2.build_messages_v2(vocab, turns)
    assert len(msgs) == 4 and msgs[0] == sf.build_messages(vocab, turns)[0]                      # identical instruction message
    t1 = v2.split_scratchpad_v2(msgs[1]["content"])
    assert t1["feedback"] is None and t1["check"] is None and v2.parse_candidates_v2(t1["candidates"]) == vocab and v2.parse_attempt(t1["action"]) == vocab[3]
    t2 = v2.split_scratchpad_v2(msgs[3]["content"])
    pairs, entries, cands = v2.parse_feedback_line(t2["feedback"]), v2.parse_check_line(t2["check"]), v2.parse_candidates_v2(t2["candidates"])
    assert pairs == [(vocab[3][i], sf.COLOR_NAMES[fb1[i]]) for i in range(5)]
    assert [w for w, _, _ in entries] == vocab and [w for w, _, vd in entries if vd == "ok"] == ex == cands
    assert v2.canonical_turn_v2(pairs, entries, cands, vocab[5]) == msgs[3]["content"]           # parse -> render is the identity
    assert sf.messages_from_history(vocab, [(msgs[1]["content"], msgs[2]["content"])]) == msgs[:3]  # evaluator prefix == SFT prefix
    assert v2.unspell("F R O S T") == "FROST" and v2.parse_candidates_v2("<candidates>FROST, S H I R T</candidates>") == ["FROST", "SHIRT"]
    with pytest.raises(ValueError):
        v2.parse_check_line("<check>F R O S T: maybe</check>")
    with pytest.raises(ValueError):
        v2.parse_feedback_line("<feedback>E grey, N grey</feedback>")
    with pytest.raises(ValueError):
        v2.build_messages_v2(vocab, [dict(turns[0], solved=False)])


def test_compile_v2_from_frozen_traces_subset(tmp_path):
    tdir, odir = str(tmp_path / "traces"), str(tmp_path / "sft_v2")
    for t in TEACHERS:
        os.makedirs(os.path.join(tdir, t))
        for sp in ("train", "val"):
            write_jsonl(os.path.join(tdir, t, f"{sp}.jsonl"), read_jsonl(os.path.join(TRACES_DIR, t, f"{sp}.jsonl"))[:25])
    c2.compile_all_v2(tdir, odir, log=lambda *a: None)
    v = c2.validate_all_v2(tdir, odir)
    assert v["status"] == "PASS", [d["hard_fail"] for d in v["datasets"].values()]
    recs = read_jsonl(os.path.join(odir, "elbo_random", "train.jsonl"))
    assert all(r["schema_version"] == v2.SFT_SCHEMA_VERSION_V2 and r["variant"] == v2.VARIANT_V2 for r in recs)
    long = max(recs, key=lambda r: r["n_attempts"])
    assert long["n_attempts"] >= 3 and long["messages"][3]["content"].startswith("<feedback>") and "<check>" in long["messages"][3]["content"]
    assert v["datasets"]["elbo_eig"]["stats"]["train"]["check_entries_per_turn_mean"] > 0
    # a corrupted record must be caught by the message-only checks
    bad = os.path.join(odir, "exact_eig", "val.jsonl")
    rows = read_jsonl(bad)
    rows[0]["messages"][-1]["content"] = rows[0]["messages"][-1]["content"].replace(": ok", ": Z grey -> out", 1)
    write_jsonl(bad, rows)
    import json as _json
    man = os.path.join(odir, "exact_eig", "manifest.json")
    m = _json.load(open(man)); m["splits"]["val"]["sha256"] = sha256_file(bad); _json.dump(m, open(man, "w"))
    assert c2.validate_dataset_v2("exact_eig", "exact_eig", tdir, odir, None)["status"] == "FAIL"
