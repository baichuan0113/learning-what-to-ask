"""The full episode loop with the mock model (3 official rows): invalid / repeat handling, tie-aware success,
diagnostics, resume, smoke checks."""
import copy
import json

import numpy as np
import pytest

from helpers import MockModel, MockTokenizer, make_policy, run_mock_records


@pytest.fixture(scope="module")
def mock_run(episodes, prompts, test_cfg):
    return run_mock_records(episodes, prompts, test_cfg, "base")


def test_loop_flags_and_feedback(mock_run, episodes):
    from movie_task import answer_for_pair, normalize_title
    from sft_format import question_text
    recs, model, tok = mock_run
    assert len(recs) == 3 and len(model.calls) == 33                       # 3 x (10 questions + 1 final)
    assert [c["max_new_tokens"] for c in model.calls[:11]] == [48] * 10 + [32]
    for i, (rec, ep) in enumerate(zip(recs, episodes)):
        seen = [normalize_title(t) for t in ep["public"]["seen_movies_names"]]
        u = np.asarray(ep["u_seen"])
        T = rec["turns"]
        assert len(T) == 10 and rec["official_row_idx"] == ep["row_idx"] and rec["official_row_sha256"] == ep["row_sha256"]
        flags = [(t["valid"], t["repeated"]) for t in T]
        assert flags == [(True, False)] * 7 + [(False, False), (True, True), (True, False)]
        for k in range(7):
            assert T[k]["pair_idx"] == [2 * k, 2 * k + 1] and T[k]["raw_equals_canonical"]
            assert T[k]["feedback"] == T[k]["environment_answer"] == answer_for_pair(u[2 * k], u[2 * k + 1])
            assert T[k]["transcript_assistant_text"] == T[k]["raw_model_output"] == question_text(seen[2 * k], seen[2 * k + 1])
        inv = T[7]
        assert inv["environment_answer"] is None and inv["feedback"] == "Invalid question." and inv["pair_idx"] is None
        assert inv["transcript_assistant_text"] == inv["raw_model_output"].strip()
        rep = T[8]
        assert rep["pair_idx"] == [1, 0] and rep["environment_answer"] == answer_for_pair(u[1], u[0])
        flip = {"Yes": "No", "No": "Yes", "No Preference": "No Preference"}
        assert rep["environment_answer"] == flip[T[0]["environment_answer"]]                # consistent answer
        last = T[9]
        assert last["pair_idx"] == [14, 15] and not last["raw_equals_canonical"]
        assert last["transcript_assistant_text"] == question_text(seen[14], seen[15]) and "  " in last["raw_model_output"]
        assert rec["rates"] == {"valid_question_rate": 0.9, "repeated_question_rate": 0.1,
                                "no_preference_rate": sum(t["environment_answer"] == "No Preference" for t in T) / 10, "distinct_pairs": 8}
        # the prompt of turn t is exactly the transcript of turns < t
        calls = model.calls[11 * i: 11 * (i + 1)]      # episodes run sequentially, 11 calls each (rows 0-2 share one public config)
        for t in range(10):
            m = calls[t]["messages"]
            assert len(m) == 2 + 2 * t
            for k in range(t):
                assert m[2 + 2 * k]["content"] == T[k]["transcript_assistant_text"] and m[3 + 2 * k]["content"] == T[k]["feedback"]
        assert calls[10]["messages"][-1]["role"] == "user" and len(calls[10]["messages"]) == 23


def test_final_scoring_per_row(mock_run, episodes):
    recs, _, _ = mock_run
    r0, r1, r2 = recs
    u = [np.asarray(e["u_unseen"]) for e in episodes]
    assert r0["final_parse_success"] and r0["success_at_10"] and r0["rank"] == 1 and r0["norm_rank"] == 0.0 and r0["norm_regret"] == 0.0
    assert r0["recommended_idx"] in episodes[0]["best_unseen_idx"] and r0["final_raw_equals_canonical"]
    assert r1["final_parse_success"] and not r1["success_at_10"] and r1["recommended_idx"] == int(np.argmin(u[1]))
    assert r1["rank"] == 40 and r1["norm_rank"] == 1.0 and abs(r1["norm_regret"] - 1.0) < 1e-6 and not r1["final_raw_equals_canonical"]
    assert not r2["final_parse_success"] and not r2["success_at_10"] and r2["recommended_idx"] is None
    assert r2["norm_rank"] == 1.0 and r2["norm_regret"] == 1.0 and r2["rank"] is None and r2["lenient_recommendation_found"] is False
    assert r2["parsed_recommendation"] is None and r2["raw_final_output"].startswith("I recommend ")
    for r in recs:
        assert r["n_optimal"] >= 1 and r["tie_group"] in ("untied_optimum", "tied_optimum") and r["theta_star"] == [float(x) for x in episodes[r["official_row_idx"]]["theta_star"]]


def test_diagnostics_present(mock_run, test_cfg):
    recs, _, _ = mock_run
    for r in recs:
        d = r["diagnostics"]
        for k in ("ref_eig_chosen_nats_by_query", "ref_eig_max_nats_by_query", "ref_eig_regret_nats_by_query",
                  "ref_eig_optimal_by_query", "ref_n_tied_optimal_by_query"):
            assert len(d[k]) == 10, k
        assert len(d["ref_p_best_by_turn"]) == 11 and all(0 <= p <= 1 for p in d["ref_p_best_by_turn"])
        assert d["ref_config"]["n_particles"] == test_cfg["diagnostics"]["n_particles"] and d["ref_config"]["tau"] == 0.1
        assert d["ref_eig_chosen_nats_by_query"][7] == 0.0 and d["ref_eig_optimal_by_query"][7] is False     # invalid turn
        assert d["ref_eig_regret_nats_by_query"][7] == d["ref_eig_max_nats_by_query"][7]
        assert all(reg >= 0 for reg in d["ref_eig_regret_nats_by_query"])
        assert r["diagnostics_wall_time_s"] >= 0 and r["wall_time_s"] >= r["generation_wall_time_s"]


def test_tie_aware_success(episodes, prompts, test_cfg):
    """Two unseen movies with identical scores: recommending either is a success; top1_stage1 only for the first argmax."""
    import evaluate_official_movie as E
    from interactive_environment import make_environment, score_final
    from model_loader import stop_token_ids
    from movie_task import episode_from_row, load_official_manifest, normalize_title, optimal_unseen
    from sft_format import recommend_text
    m = load_official_manifest(verify=False)
    row = copy.deepcopy(m["rows"][0])
    ep0 = episodes[0]
    best = int(ep0["best_unseen_idx"][0])
    other = 39 if best != 39 else 38
    row["unseen_movies_attribute_scores"][other] = list(row["unseen_movies_attribute_scores"][best])
    ep = episode_from_row(row, 0)
    ep["row_sha256"], (ep["best_unseen_idx"], _) = "tie-test", optimal_unseen(ep["u_unseen"])
    ep["n_optimal"], ep["tie_group"] = len(ep["best_unseen_idx"]), "tied_optimum"
    assert sorted(ep["best_unseen_idx"]) == sorted([best, other]) and ep["n_optimal"] == 2
    unseen = [normalize_title(t) for t in ep["public"]["unseen_movies_names"]]
    for idx in (best, other):
        env = make_environment(ep, test_cfg)
        fin = score_final(recommend_text(unseen[idx]), env)
        assert fin["success_at_10"] and fin["rank"] == 1 and fin["norm_regret"] == 0.0 and fin["n_optimal"] == 2
        assert fin["top1_stage1"] == (idx == min(best, other))
    # the full loop on the tied episode: the scripted policy recommends best_unseen_idx[0]
    model, tok = MockModel(make_policy([ep], prompts)), MockTokenizer()
    rec = E.run_episode(model, tok, stop_token_ids(model, tok), test_cfg, prompts["prompts"], ep, "base")
    assert rec["success_at_10"] and rec["tie_group"] == "tied_optimum" and rec["n_optimal"] == 2 and sorted(rec["best_unseen_idx"]) == sorted([best, other])


def test_resume_and_immutability(tmp_path, mock_run):
    import evaluate_official_movie as E
    recs, _, _ = mock_run
    d = str(tmp_path / "base")
    E.write_json_atomic(E.episode_path(d, 0), recs[0])
    E.write_json_atomic(E.episode_path(d, 1), recs[1])
    (tmp_path / "base" / "episodes" / "row_0002.json").write_text("{not json")
    incomplete = copy.deepcopy(recs[2])
    incomplete["turns"] = incomplete["turns"][:5]
    E.write_json_atomic(E.episode_path(d, 3), incomplete)
    done = E.load_completed(d, "base")
    assert sorted(done) == [0, 1] and done[1]["turns"][8]["repeated"]
    assert E.load_completed(d, "elbo_eig_student") == {}
    assert E.episode_path(d, 7).endswith("episodes/row_0007.json")
    h = {"a": 1}
    E.write_or_check_frozen(str(tmp_path / "f.json"), h, "frozen")
    E.write_or_check_frozen(str(tmp_path / "f.json"), h, "frozen")
    with pytest.raises(RuntimeError, match="differs"):
        E.write_or_check_frozen(str(tmp_path / "f.json"), {"a": 2}, "frozen")


def test_smoke_checks_logic(mock_run, episodes, prompts, test_cfg):
    import evaluate_official_movie as E
    from model_loader import tokenizer_fingerprint
    recs, model, tok = mock_run
    fp = tokenizer_fingerprint(tok)
    by_idx = {e["row_idx"]: e for e in episodes}
    chk = E.smoke_checks(recs, "base", model, tok, fp, fp, prompts, test_cfg, by_idx)
    assert chk["status"] == "PASS", chk
    for k in ("model_loaded", "adapter_presence_matches_condition", "same_tokenizer_as_training", "same_prompt_hash", "ten_turn_loop",
              "question_parser_roundtrip", "recommendation_parser_roundtrip", "environment_answer_lookup", "final_scorer_ran",
              "diagnostics_present", "any_well_formed_question", "any_well_formed_recommendation"):
        assert chk[k] is True, k
    assert chk["n_records"] == 3
    chk2 = E.smoke_checks(recs, "elbo_eig_student", model, tok, fp, fp, prompts, test_cfg, by_idx)
    assert chk2["status"] == "FAIL" and chk2["adapter_presence_matches_condition"] is False
    chk3 = E.smoke_checks(recs, "base", model, tok, dict(fp, vocab_sha256="other"), fp, prompts, test_cfg, by_idx)
    assert chk3["status"] == "FAIL" and chk3["same_tokenizer_as_training"] is False
    tampered = copy.deepcopy(recs)
    tampered[0]["turns"][0]["feedback"] = tampered[0]["turns"][0]["environment_answer"] = "Maybe"
    assert E.smoke_checks(tampered, "base", model, tok, fp, fp, prompts, test_cfg, by_idx)["environment_answer_lookup"] is False
    tampered = copy.deepcopy(recs)
    tampered[1]["success_at_10"] = True
    assert E.smoke_checks(tampered, "base", model, tok, fp, fp, prompts, test_cfg, by_idx)["final_scorer_ran"] is False


def test_has_adapter_detects_lora_mock():
    from model_loader import has_adapter
    assert has_adapter(MockModel(lambda m: "", with_adapter=True)) and not has_adapter(MockModel(lambda m: ""))
