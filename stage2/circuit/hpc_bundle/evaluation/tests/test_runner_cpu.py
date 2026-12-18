"""CPU dry-run of the episode loop + resume + smoke checks with a scripted stand-in for the LLM."""
import json
import os

import pytest

from evaluation.tests.helpers import BUNDLE, CONFIG_PATH


class _Tok:
    pad_token_id, eos_token_id = 1, 2


def _scripted_generate(model, tok, messages, max_new_tokens, stop_ids):
    """Valid distinct queries on turns 1-15, a repeat on 16, garbage on 17-18, a correct-length guess."""
    from sft_format import action_to_query_text
    n_hist = (len(messages) - 2) // 2
    if messages[-1]["content"].startswith("Your query budget is exhausted"):
        text = "<guess>" + "0" * 24 + "</guess>"
    elif n_hist < 15:
        text = action_to_query_text(n_hist)
    elif n_hist == 15:
        text = action_to_query_text(0)                       # repeat
    else:
        text = "Let me think about circuit A..."
    return {"text": text, "prompt_tokens": 10 + n_hist, "new_tokens": 8, "hit_stop": True, "truncated": False}


def test_run_episode_loop_and_resume(tmp_path, monkeypatch, episodes, prompts, cfg):
    import evaluate_official_circuit as E
    monkeypatch.setattr(E, "generate_greedy", _scripted_generate)
    ep = episodes[0]
    rec = E.run_episode(object(), _Tok(), [2], cfg, prompts["prompts"], ep, "base")
    assert len(rec["turns"]) == 18 and rec["official_row_idx"] == 0 and rec["model_condition"] == "base"
    flags = [(t["valid"], t["repeated"]) for t in rec["turns"]]
    assert flags[:15] == [(True, False)] * 15 and flags[15] == (True, True) and flags[16:] == [(False, False)] * 2
    assert rec["turns"][15]["environment_answer"] == rec["turns"][0]["environment_answer"]
    assert rec["turns"][16]["environment_answer"] is None and rec["turns"][16]["feedback"] == "Invalid query."
    assert rec["turns"][16]["exact_selected_eig"] == 0.0 and rec["turns"][16]["eig_optimal"] is False
    for t in rec["turns"][:15]:
        assert t["environment_answer"] == int(rec["theta_star"][t["action_id"]])
    assert rec["final_parse_success"] and not rec["success_at_18"] and 0 <= rec["bit_accuracy_at_18"] <= 1
    assert rec["version_space_size_final"] >= 1
    # resume: a completed episode file is picked up, a corrupt one is ignored
    cond_dir = tmp_path / "base"
    E.write_json_atomic(E.episode_path(str(cond_dir), 0), rec)
    (cond_dir / "episodes" / "row_00001.json").write_text("{not json")
    done = E.load_completed(str(cond_dir), "base")
    assert list(done) == [0] and done[0]["turns"][5]["action_id"] == 5
    assert E.load_completed(str(cond_dir), "elbo_eig_student") == {}


def test_smoke_checks_logic(monkeypatch, episodes, prompts, cfg):
    import evaluate_official_circuit as E
    monkeypatch.setattr(E, "generate_greedy", _scripted_generate)
    recs = [E.run_episode(object(), _Tok(), [2], cfg, prompts["prompts"], ep, "base") for ep in episodes[:2]]
    fp = {"vocab_sha256": "x", "chat_template_sha256": "y"}
    monkeypatch.setattr(E, "has_adapter", lambda m: False)
    chk = E.smoke_checks(recs, "base", object(), _Tok(), fp, fp, prompts, cfg)
    assert chk["status"] == "PASS" and chk["environment_answer_lookup"] and chk["eighteen_turn_loop"]
    chk2 = E.smoke_checks(recs, "elbo_eig_student", object(), _Tok(), fp, fp, prompts, cfg)
    assert chk2["status"] == "FAIL" and not chk2["adapter_presence_matches_condition"]


def test_frozen_hashes_and_immutability(tmp_path, cfg, prompts):
    import evaluate_official_circuit as E
    c = dict(cfg)
    h = E.frozen_input_hashes(c | {"_config_sha256": "abc"}, prompts)
    assert h["prompt_template_sha256"] == cfg["expected_prompt_template_sha256"]
    assert len(h["student_adapter_model_sha256"]) == 64
    p = tmp_path / "frozen.json"
    E.write_or_check_frozen(str(p), h, "frozen")
    E.write_or_check_frozen(str(p), h, "frozen")                     # identical -> fine
    with pytest.raises(RuntimeError, match="differs"):
        E.write_or_check_frozen(str(p), h | {"base_model": "other"}, "frozen")
    bad = c | {"_config_sha256": "abc", "expected_prompt_template_sha256": "0" * 64}
    with pytest.raises(RuntimeError, match="prompt template"):
        E.frozen_input_hashes(bad, prompts)
