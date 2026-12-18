"""CPU tests of the word evaluator with scripted policies (no model weights).  Run ALONE (module names collide with the
training tests' helpers): python -m pytest evaluation/official/tests -q -p no:cacheprovider"""

import json
import os

import pytest
import yaml

import evaluate_official_word as ev
import interactive_environment as ie
import metrics as mt
from stage2_word_guess import sft_format as sf
from stage2_word_guess import sft_format_v2 as v2
from stage2_word_guess.common import OFFICIAL_MANIFEST, VOCAB_SIZE
from stage1_word_guess.feedback import encode, wordle_feedback

EPS = ie.load_official_episodes(OFFICIAL_MANIFEST)[:3]


def oracle_gen(ep):
    """Scripted policy: writes the exact consistent set and guesses its first element (solves in a few turns)."""
    env_hist = []

    def gen(msgs, budget):
        # rebuild history from the transcript (user feedback messages after each assistant attempt)
        hist = []
        for k in range(1, len(msgs) - 1, 2):
            g = sf.parse_attempt(sf.split_scratchpad(msgs[k]["content"])["action"])
            fb = [{"grey": 0, "yellow": 1, "green": 2}[x.strip()] for x in msgs[k + 1]["content"].split(",")]
            hist.append((g, encode(fb)))
        cs = ie.consistent_indices(ep["vocab"], hist)
        text = sf.candidates_text([ep["vocab"][i] for i in cs]) + "\n" + sf.attempt_text(ep["vocab"][cs[0]])
        return {"text": text, "prompt_tokens": 10, "new_tokens": 5, "truncated": False}
    return gen


def garbage_gen(msgs, budget):
    return {"text": "I think the word might be something.", "prompt_tokens": 10, "new_tokens": 8, "truncated": False}


def test_official_rows_and_prefix_equality():
    ep = EPS[0]
    assert len(ep["vocab"]) == VOCAB_SIZE and ep["secret_word"] in ep["vocab"]
    env = ie.LLMWordEnv(ep)
    prompts = ie.prompt_info_frozen()["prompts"]
    msgs = env.messages(prompts)
    assert len(msgs) == 1 and msgs[0]["role"] == "user" and "[VOCAB]" not in msgs[0]["content"]
    env.step(sf.candidates_text(ep["vocab"]) + "\n" + sf.attempt_text(ep["vocab"][1]))
    turns = [{"candidates_before": list(range(40)), "guess": ep["vocab"][1], "feedback_text": env.turns[0]["feedback_text"], "solved": False},
             {"candidates_before": env.exact_set(), "guess": ep["secret_word"], "feedback_text": "", "solved": True}]
    sft = sf.build_messages(ep["vocab"], turns)
    assert env.messages(prompts) == sft[:3]                      # evaluator prefix == SFT transcript prefix


def test_policy_invalid_repeat_valid_and_scoring():
    ep = EPS[0]
    env = ie.LLMWordEnv(ep)
    r = env.step("no tag here")
    assert not r["valid"] and r["feedback_text"] == sf.INVALID_FEEDBACK and r["feedback_code"] is None
    r = env.step("<attempt>ZZZZZ</attempt>")
    assert not r["valid"] and r["parsed_attempt"] == "ZZZZZ"
    w = [x for x in ep["vocab"] if x != ep["secret_word"]][0]
    r = env.step(f"blah <attempt>{w.lower()}</attempt>")
    assert r["valid"] and not r["repeated"] and r["feedback_text"] == sf.feedback_text(wordle_feedback(ep["secret_word"], w))
    r = env.step(f"<attempt>{w}</attempt>")
    assert r["valid"] and r["repeated"]
    assert env.turns_used == 4 and not env.solved
    r = env.step(sf.attempt_text(ep["secret_word"]))
    assert r["solved"] and env.solved
    res = env.result()
    assert res["attempts"] == 5 and res["success_at"]["5"] and not res["success_at"]["4"] and res["n_invalid"] == 2 and res["n_repeated"] == 1


def test_candidates_diagnostics_and_commit():
    ep = EPS[1]
    env = ie.LLMWordEnv(ep)
    ex = env.exact_set()
    r = env.step(sf.candidates_text([ep["vocab"][i] for i in ex]) + "\n" + sf.attempt_text(ep["vocab"][3]))
    assert r["candidates_ok"] and r["candidates_equal_exact"] and r["secret_in_candidates"] and r["candidates_jaccard"] == 1.0
    # wrong candidate set: half of the vocabulary
    r2 = env.step(sf.candidates_text(ep["vocab"][:20]) + "\n" + sf.attempt_text(ep["vocab"][5]))
    assert r2["candidates_ok"] and not r2["candidates_equal_exact"] and 0 < r2["candidates_jaccard"] < 1
    r3 = env.step("<candidates>NOTAWORD, X</candidates>\n" + sf.attempt_text(ep["vocab"][6]))
    assert not r3["candidates_ok"] and r3["candidates_tag_present"]


def test_run_episode_oracle_and_garbage():
    cfg = {"decoding": {"max_new_tokens": 256}}
    prompts = ie.prompt_info_frozen()["prompts"]
    for ep in EPS:
        rec = ev.run_episode(oracle_gen(ep), cfg, prompts, ep, "oracle")
        assert rec["solved"] and rec["attempts"] <= 6 and all(t["candidates_equal_exact"] for t in rec["turns"])
        assert ev.record_complete(rec, "oracle")
    rec = ev.run_episode(garbage_gen, cfg, prompts, EPS[0], "garbage")
    assert not rec["solved"] and rec["attempts"] == 40 and len(rec["turns"]) == 40 and rec["n_invalid"] == 40
    assert ev.record_complete(rec, "garbage")
    agg = mt.aggregate([rec])
    assert agg["invalid_attempt_rate"] == 1.0 and agg["mean_attempts"] == 40


def test_metrics_pairing_and_tests():
    cfg = {"decoding": {"max_new_tokens": 256}}
    prompts = ie.prompt_info_frozen()["prompts"]
    a = [ev.run_episode(oracle_gen(ep), cfg, prompts, ep, "a") for ep in EPS]
    b = [ev.run_episode(garbage_gen, cfg, prompts, ep, "b") for ep in EPS]
    c = mt.compare_pair(a, b, 200, 0)
    assert c["attempts"]["b_more"] == 3 and c["bootstrap"]["attempts_diff_b_minus_a"]["ci_low"] > 0
    assert c["success"]["3"]["counts"]["a_only_correct"] == sum(r["success_at"]["3"] for r in a)
    same = mt.compare_pair(a, a, 200, 0)
    assert same["attempts"]["tie"] == 3 and same["attempts"]["wilcoxon"]["p_value"] == 1.0 and same["success"]["3"]["mcnemar_exact"]["p_value"] == 1.0
    assert mt.mcnemar_exact(5, 0)["p_value"] < 0.1


def oracle_gen_v2(ep):
    """Scripted v2 policy: feedback line + check line over the previous written candidates + spelled exact set + first candidate."""
    def gen(msgs, budget):
        hist, prev = [], None
        for k in range(1, len(msgs) - 1, 2):
            sp = v2.split_scratchpad_v2(msgs[k]["content"])
            g = sf.parse_attempt(sp["action"])
            fb = v2.feedback_ints_from_text(msgs[k + 1]["content"])
            hist.append((g, encode(fb)))
            prev = (v2.parse_candidates_v2(sp["candidates"]), g, fb)
        cs = ie.consistent_indices(ep["vocab"], hist)
        cands = [ep["vocab"][i] for i in cs]
        text = v2.assistant_turn_v2(cands, cands[0]) if prev is None else v2.assistant_turn_v2(cands, cands[0], prev[0], prev[1], prev[2])
        return {"text": text, "prompt_tokens": 10, "new_tokens": 5, "truncated": False}
    return gen


def test_v2_environment_diagnostics_and_prefix_equality():
    ep = EPS[0]
    prompts = ie.prompt_info_frozen()["prompts"]
    env = ie.LLMWordEnv(ep, protocol="v2")
    r1 = env.step(v2.assistant_turn_v2(ep["vocab"], ep["vocab"][1]))
    assert r1["valid"] and r1["candidates_equal_exact"] and r1["v2_format_ok"] and r1["raw_equals_canonical"] and r1["v2_turn_kind"] == "first"
    turns = [{"candidates_before": list(range(40)), "guess": ep["vocab"][1], "feedback_text": env.turns[0]["feedback_text"], "solved": False},
             {"candidates_before": env.exact_set(), "guess": ep["secret_word"], "feedback_text": "", "solved": True}]
    sft = v2.build_messages_v2(ep["vocab"], turns)
    assert env.messages(prompts) == sft[:3]                                  # evaluator prefix == v2 SFT transcript prefix
    fb = env.turns[0]["feedback"]
    cands = [ep["vocab"][i] for i in env.exact_set()]
    r2 = env.step(v2.assistant_turn_v2(cands, ep["secret_word"], ep["vocab"], ep["vocab"][1], fb))
    assert r2["solved"] and r2["feedback_line_correct"] and r2["check_covers_previous"] and r2["check_verdict_accuracy"] == 1.0
    assert r2["check_reason_exact"] == 1.0 and r2["check_ok_equals_candidates"] and r2["candidates_equal_exact"] and r2["raw_equals_canonical"]
    assert r2["transcript_text"] == sft[3]["content"]
    # wrong feedback line + wrong verdicts (everything 'ok') are measured, not scored
    env2 = ie.LLMWordEnv(ep, protocol="v2")
    env2.step(v2.assistant_turn_v2(ep["vocab"], ep["vocab"][1]))
    bad = ("<feedback>A grey, B grey, C grey, D grey, E grey</feedback>\n<check>" + "; ".join(f"{v2.spell(w)}: ok" for w in ep["vocab"]) + "</check>\n"
           + v2.candidates_text_v2(ep["vocab"]) + "\n" + sf.attempt_text(ep["vocab"][2]))
    r = env2.step(bad)
    assert r["valid"] and r["feedback_line_correct"] is False and r["check_covers_previous"] and 0 < r["check_verdict_accuracy"] < 1 and r["check_ok_equals_candidates"]
    assert not r["candidates_equal_exact"] and r["v2_format_ok"]
    r = env2.step("nothing useful")
    assert not r["valid"] and r["v2_format_ok"] is False and r["feedback_line_correct"] is None
    # packed words are accepted in v2 candidates; a v1-style output under v2 parses too (no feedback/check -> format not ok on turn >= 2)
    r = env2.step(sf.candidates_text(ep["vocab"][:3]) + "\n" + sf.attempt_text(ep["vocab"][3]))
    assert r["valid"] and r["candidates_ok"] and not r["v2_format_ok"]


def test_run_episode_v2_oracle_budget_and_metrics():
    cfg = {"decoding": {"max_new_tokens": 256, "max_new_tokens_v2": 1024}}
    prompts = ie.prompt_info_frozen()["prompts"]
    recs = []
    for ep in EPS:
        rec = ev.run_episode(oracle_gen_v2(ep), cfg, prompts, ep, "oracle_v2", "v2")
        assert rec["solved"] and rec["protocol"] == "v2" and all(t["candidates_equal_exact"] and t["v2_format_ok"] for t in rec["turns"])
        assert all(t["check_verdict_accuracy"] == 1.0 for t in rec["turns"][1:])
        recs.append(rec)
    agg = mt.aggregate(recs)
    assert agg["v2_turns"] == sum(len(r["turns"]) for r in recs) and agg["v2_format_ok_rate"] == 1.0
    assert agg["v2_check_verdict_accuracy_mean"] == 1.0 and agg["v2_feedback_line_correct_rate"] == 1.0 and agg["v2_check_ok_equals_candidates_rate"] == 1.0
    v1 = mt.aggregate([ev.run_episode(oracle_gen(EPS[0]), cfg, prompts, EPS[0], "oracle", "v1")])
    assert v1["v2_turns"] == 0 and v1["v2_format_ok_rate"] != v1["v2_format_ok_rate"]         # NaN for v1 records
    assert ev.budget_of(cfg, "v2") == 1024 and ev.budget_of(cfg, "v1") == 256
    with pytest.raises(RuntimeError):
        ev.budget_of({"decoding": {"max_new_tokens": 256}}, "v2")


def _mock_setup(monkeypatch, tmp_path, conditions, students, protocols=None):
    """Write a 3-row official config and monkeypatch the model stack with scripted policies."""
    cfg = {"experiment_name": "test", "rows": {"source": "official", "limit": 3}, "expected_rows": 3,
           "official_manifest": OFFICIAL_MANIFEST, "expected_manifest_file_sha256": ie.sha256_file(OFFICIAL_MANIFEST),
           "expected_prompt_template_sha256": ie.prompt_info_frozen()["template_sha256"], "frozen_sha256_lists": [],
           "base_model": "meta-llama/Llama-3.1-8B-Instruct", "local_files_only": True, "conditions": conditions, "students": {},
           "key_contrasts": [[c, conditions[0], f"{c} vs base"] for c in conditions[1:]] if len(conditions) > 1 else [],
           "max_turns": 40, "decoding": {"do_sample": False, "num_beams": 1, "max_new_tokens": 256, "max_new_tokens_v2": 1024, "dtype": "bfloat16", "attn_implementation": "sdpa",
                                          "pad_token": "<|finetune_right_pad_id|>", "batch_size": 1, "seed": 0},
           "smoke": {"rows_per_condition": 2}, "bootstrap": {"enabled": True, "samples": 200, "seed": 0},
           "output_dir": str(tmp_path / "out"), "require_base_first": conditions[0] == "base"}
    for c in students:
        ad = tmp_path / c / "adapter_final"
        ad.mkdir(parents=True)
        (ad / "adapter_model.safetensors").write_bytes(b"x")
        (ad / "adapter_config.json").write_text("{}")
        (tmp_path / c / "tokenizer").mkdir()
        cfg["students"][c] = {"teacher": "elbo_eig", "display": c, "teacher_source": "test", "adapter": str(ad), "protocol": (protocols or {}).get(c, "v1"),
                              "training_report": str(tmp_path / c / "training_report.md"), "training_tokenizer": str(tmp_path / c / "tokenizer")}
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))

    class Tok:
        pad_token_id, eos_token_id = 1, 2
    fp = {"vocab_sha256": "v", "chat_template_sha256": "t", "eos_token": "<e>", "eos_token_id": 2, "pad_token": "<p>", "pad_token_id": 1, "vocab_size": 3}
    policies = {"base": garbage_gen}
    monkeypatch.setattr(ev, "load_tokenizer", lambda cfg: Tok())
    monkeypatch.setattr(ev, "tokenizer_fingerprint", lambda tok: fp)
    monkeypatch.setattr(ev, "training_tokenizer_fingerprint", lambda cfg, c: (fp, "mock"))
    monkeypatch.setattr(ev, "load_model", lambda cfg, c, device: {"condition": c})
    monkeypatch.setattr(ev, "has_adapter", lambda m: m["condition"] != "base")
    monkeypatch.setattr(ev, "stop_token_ids", lambda m, t: [2])
    monkeypatch.setattr(ev, "environment_versions", lambda: {"hostname": "test"})
    state = {"ep": None}

    def gen(model, tok, msgs, budget, stop_ids):
        if model["condition"] == "base":
            return garbage_gen(msgs, budget)
        ep = next(e for e in ie.load_official_episodes(OFFICIAL_MANIFEST)[:3] if e["vocab"] == sf.instruction_message.__globals__["load_instruction"]() and False) if False else None
        # find the episode from the vocabulary in the first message
        vocab = msgs[0]["content"].split("vocabulary: [")[1].split("]")[0].split(", ")
        ep = next(e for e in EPS if e["vocab"] == vocab)
        if model["condition"].endswith("_v2"):
            return oracle_gen_v2(ep)(msgs, budget)
        return oracle_gen(ep)(msgs, budget)
    monkeypatch.setattr(ev, "generate_greedy", gen)
    return str(p), cfg


def test_full_pipeline_with_shards_finalize_compare_and_immutability(monkeypatch, tmp_path):
    cfg_path, cfg = _mock_setup(monkeypatch, tmp_path, ["base", "elbo_eig_student"], ["elbo_eig_student"])
    assert ev.main(["--config", cfg_path, "--condition", "base", "--mode", "smoke", "--device", "cpu"]) == 0
    assert ev.main(["--config", cfg_path, "--condition", "elbo_eig_student", "--mode", "smoke", "--device", "cpu"]) == 0
    for k in range(2):
        assert ev.main(["--config", cfg_path, "--condition", "elbo_eig_student", "--mode", "full", "--shard", f"{k}/2", "--device", "cpu"]) == 0
    assert ev.main(["--config", cfg_path, "--condition", "elbo_eig_student", "--mode", "finalize"]) == 0
    assert ev.main(["--config", cfg_path, "--condition", "base", "--mode", "full", "--device", "cpu"]) == 0
    out = cfg["output_dir"]
    m = json.load(open(os.path.join(out, "elbo_eig_student", "metrics.json")))
    assert m["overall"]["n_episodes"] == 3 and m["overall"]["solved_rate"] == 1.0 and m["overall"]["candidates_equal_exact_rate"] == 1.0
    mb = json.load(open(os.path.join(out, "base", "metrics.json")))
    assert mb["overall"]["mean_attempts"] == 40
    with pytest.raises(RuntimeError):
        ev.main(["--config", cfg_path, "--condition", "base", "--mode", "full", "--device", "cpu"])          # immutable
    import compare_multi_conditions as cm
    import report_multi_evaluation as rp
    res = cm.build(cfg_path, out, write=True)
    assert "elbo_eig_student_vs_base" in res["comparisons"]
    d = res["comparisons"]["elbo_eig_student_vs_base"]["bootstrap"]["attempts_diff_b_minus_a"]
    assert d["ci_high"] < 0
    text = rp.render(yaml.safe_load(open(cfg_path)), out)
    assert "EVALUATION COMPLETE" in text and "fewer attempts" in text
    with pytest.raises(RuntimeError):
        ev.main(["--config", cfg_path, "--condition", "base", "--mode", "smoke", "--device", "cpu"])         # completed dir


def test_frozen_hash_guard_rejects_code_change(monkeypatch, tmp_path):
    cfg_path, cfg = _mock_setup(monkeypatch, tmp_path, ["base"], [])
    assert ev.main(["--config", cfg_path, "--condition", "base", "--mode", "full", "--limit", "3", "--device", "cpu"]) == 0
    h = json.load(open(os.path.join(cfg["output_dir"], "frozen_input_hashes.json")))
    h["code_sha256"]["metrics.py"] = "changed"
    json.dump(h, open(os.path.join(cfg["output_dir"], "frozen_input_hashes.json"), "w"))
    os.remove(os.path.join(cfg["output_dir"], "base", "metrics.json"))
    with pytest.raises(RuntimeError, match="frozen_input_hashes"):
        ev.main(["--config", cfg_path, "--condition", "base", "--mode", "full", "--device", "cpu"])


def test_full_pipeline_with_a_v2_student(monkeypatch, tmp_path):
    cfg_path, cfg = _mock_setup(monkeypatch, tmp_path, ["base", "elbo_eig_student", "elbo_eig_student_v2"], ["elbo_eig_student", "elbo_eig_student_v2"],
                                protocols={"elbo_eig_student_v2": "v2"})
    for c in ("base", "elbo_eig_student", "elbo_eig_student_v2"):
        assert ev.main(["--config", cfg_path, "--condition", c, "--mode", "smoke", "--device", "cpu"]) == 0
        assert ev.main(["--config", cfg_path, "--condition", c, "--mode", "full", "--device", "cpu"]) == 0
    out = cfg["output_dir"]
    h = json.load(open(os.path.join(out, "frozen_input_hashes.json")))
    assert h["protocols"] == {"base": "v1", "elbo_eig_student": "v1", "elbo_eig_student_v2": "v2"}
    m = json.load(open(os.path.join(out, "elbo_eig_student_v2", "metrics.json")))
    assert m["run_meta"]["protocol"] == "v2" and m["run_meta"]["max_new_tokens"] == 1024
    assert m["overall"]["solved_rate"] == 1.0 and m["overall"]["v2_check_verdict_accuracy_mean"] == 1.0 and m["overall"]["candidates_equal_exact_rate"] == 1.0
    m1 = json.load(open(os.path.join(out, "elbo_eig_student", "metrics.json")))
    assert m1["run_meta"]["protocol"] == "v1" and m1["run_meta"]["max_new_tokens"] == 256 and m1["overall"]["v2_turns"] == 0
    import compare_multi_conditions as cm
    import report_multi_evaluation as rp
    res = cm.build(cfg_path, out, write=True)
    table = open(os.path.join(out, "results_table.md")).read()
    assert "v2 letter-scratchpad diagnostics" in table and "elbo_eig_student_v2_vs_base" in res["comparisons"]
    text = rp.render(yaml.safe_load(open(cfg_path)), out)
    assert "v2 letter scratchpad" in text and "EVALUATION COMPLETE" in text
    import compare_runs as cr
    md = str(tmp_path / "cross.md")
    assert cr.main(["--a", out, "--cond-a", "elbo_eig_student", "--b", out, "--cond-b", "elbo_eig_student_v2", "--label", "v2 vs v1", "--out", md, "--samples", "200"]) == 0
    assert "Paired comparison across runs" in open(md).read() and os.path.exists(str(tmp_path / "cross.json"))
