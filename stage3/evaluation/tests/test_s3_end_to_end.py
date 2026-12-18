"""CPU end-to-end tests of the s3 code paths inside the Stage-2 evaluators (mock generation, no model, MTP_OFFLINE=1):
a foreign scratchpad written before the native action must parse as that action, be recorded (s3_* fields, protocol "s3")
and be kept in the transcript; native-only outputs must behave exactly as under the frozen protocol.  One task per test
module import (the three evaluators share module names), so each test re-imports its evaluator under a fresh interpreter
state via importlib after clearing the shared names.

    MTP_OFFLINE=1 python -m pytest stage3/evaluation/tests -q -p no:cacheprovider
"""
import importlib
import json
import os
import sys

import numpy as np
import pytest
import yaml

STAGE2 = "/path/to/REPO_ROOT/stage2"
STAGE3 = "/path/to/REPO_ROOT/stage3"
EVAL_DIRS = {"circuit": f"{STAGE2}/circuit/hpc_bundle/evaluation", "movie": f"{STAGE2}/movie/hpc_bundle_movie/evaluation/official_v2",
             "word": f"{STAGE2}/word/hpc_bundle_word/evaluation/official"}
BUNDLES = {"circuit": f"{STAGE2}/circuit/hpc_bundle", "movie": f"{STAGE2}/movie/hpc_bundle_movie", "word": f"{STAGE2}/word/hpc_bundle_word"}
DRIVERS = {"circuit": "evaluate_official_circuit", "movie": "evaluate_official_movie", "word": "evaluate_official_word"}
CONFIGS = {"circuit": f"{STAGE3}/evaluation/configs/p0_circuit_official300.yaml", "movie": f"{STAGE3}/evaluation/configs/p0_movie_official400.yaml",
           "word": f"{STAGE3}/evaluation/configs/p0_word_official400.yaml"}
SHARED = ("interactive_environment", "s3_protocol", "model_loader", "metrics", "sft_format", "sft_format_v2", "exact_eig_diagnostics",
          "particle_eig_diagnostics", "movie_task", "movie_environment", "master_trace_schema", "compare_multi_conditions", "report_multi_evaluation")


def load(task):
    for name in SHARED + tuple(DRIVERS.values()):
        sys.modules.pop(name, None)
    for name in [m for m in sys.modules if m.startswith("stage2_word_guess") or m.startswith("stage1_word_guess")]:
        sys.modules.pop(name, None)
    sys.path[:0] = [EVAL_DIRS[task], BUNDLES[task]]
    os.environ["MTP_OFFLINE"] = "1"
    E = importlib.import_module(DRIVERS[task])
    assert E.__file__.startswith(EVAL_DIRS[task]), E.__file__
    return E


def fake_gen(policy):
    """generate_greedy replacement: policy(messages) -> text."""
    def gen(model, tok, messages, max_new_tokens, stop_ids):
        text = policy(messages)
        return {"text": text, "prompt_tokens": 10, "new_tokens": len(text.split()), "hit_stop": True, "truncated": False}
    return gen


def s3_config(task, out_dir):
    cfg = yaml.safe_load(open(CONFIGS[task]))
    cfg["output_dir"] = str(out_dir)
    cfg["_config_path"] = CONFIGS[task]
    cfg["_config_sha256"] = "test"
    if task == "movie":
        cfg["diagnostics"] = dict(cfg["diagnostics"], n_particles=2000)
    return cfg


# ---------------------------------------------------------------------------
def test_circuit_s3_path(tmp_path, monkeypatch):
    E = load("circuit")
    from interactive_environment import load_official_episodes, prompt_info
    from sft_format import action_to_query_text
    cfg = s3_config("circuit", tmp_path / "out")
    eps = load_official_episodes(os.path.join(BUNDLES["circuit"], cfg["official_manifest"]))
    prompts = prompt_info(os.path.join(BUNDLES["circuit"], cfg["prompt_dir"]))["prompts"]
    ep = eps[0]
    order = list(range(24))
    state = {"t": 0}

    def policy(messages):                       # word-style state before every circuit action; the final guess = the truth
        if messages[-1]["content"].startswith("Your query budget is exhausted"):
            return "<candidates>A B C</candidates>\n<guess>" + "".join(str(int(b)) for b in ep["theta_star"]) + "</guess>"
        a = order[state["t"]]
        state["t"] += 1
        return "<feedback>x grey</feedback>\n<check>A: ok</check>\n<candidates>A</candidates>\n" + action_to_query_text(a)

    monkeypatch.setattr(E, "generate_greedy", fake_gen(policy))
    rec = E.run_episode(None, None, [], cfg, prompts, ep, "word_elbo_eig_v2_student")
    assert rec["protocol"] == "s3" and len(rec["turns"]) == 18
    assert all(t["valid"] and not t["repeated"] for t in rec["turns"]), [t["valid"] for t in rec["turns"]]
    assert all(t["s3_had_foreign"] and t["s3_foreign_tags"] == ["feedback", "check", "candidates"] for t in rec["turns"])
    assert rec["success_at_18"] and rec["final_parse_success"] and rec["final_s3_had_foreign"] and rec["final_s3_foreign_tags"] == ["candidates"]
    assert rec["version_space_size_final"] >= 1 and rec["bit_accuracy_at_18"] == 1.0
    # the same outputs under the frozen v1 protocol are all invalid (strict parser) -> s3 removes exactly the serialisation confound
    cfg_v1 = dict(cfg, condition_protocols={c: "v1" for c in cfg["conditions"]})
    state["t"] = 0
    rec_v1 = E.run_episode(None, None, [], cfg_v1, prompts, ep, "word_elbo_eig_v2_student")
    assert rec_v1["protocol"] == "v1" and not any(t["valid"] for t in rec_v1["turns"]) and not rec_v1["final_parse_success"]
    assert "s3_had_foreign" not in rec_v1["turns"][0] and "final_s3_had_foreign" not in rec_v1
    # native-only outputs under s3 == the frozen behaviour (no foreign fields set)
    state["t"] = 0
    monkeypatch.setattr(E, "generate_greedy", fake_gen(lambda m: (action_to_query_text(order[(state.__setitem__('t', state['t'] + 1) or state['t']) - 1])
                                                                   if not m[-1]["content"].startswith("Your query budget") else "<guess>" + "0" * 24 + "</guess>")))
    rec_n = E.run_episode(None, None, [], cfg, prompts, ep, "base")
    assert all(t["valid"] and not t["s3_had_foreign"] for t in rec_n["turns"]) and rec_n["final_parse_success"] and not rec_n["final_s3_had_foreign"]
    # aggregate + protocol record
    from metrics import aggregate
    agg = aggregate([rec, rec_n])
    assert agg["n_episodes"] == 2 and agg["valid_query_rate"] == 1.0 and 0.0 <= agg["identified_at_18_rate"] <= 1.0
    pr = E.protocol_record(cfg)
    assert pr["protocols"]["s3"]["task"] == "circuit" and pr["query_budget"] == 18
    assert E.protocol_record(cfg_v1) is E.PROTOCOL
    # budgets / protocol resolution
    from model_loader import budgets_of, protocol_of
    assert protocol_of(cfg, "base") == "s3" and budgets_of(cfg, "base") == {"query_max_new_tokens": 256, "final_max_new_tokens": 128}
    assert protocol_of(cfg_v1, "base") == "v1" and budgets_of(cfg_v1, "base") == {"query_max_new_tokens": 32, "final_max_new_tokens": 64}


def test_movie_s3_path(tmp_path, monkeypatch):
    E = load("movie")
    from interactive_environment import load_episodes, prompt_info
    from model_loader import prompt_dir_of, resolve
    from sft_format import question_text, recommend_text
    cfg = s3_config("movie", tmp_path / "out")
    cfg["rows"] = dict(cfg["rows"], limit=2)
    cfg["expected_rows"] = 2
    eps = load_episodes(cfg)
    ep = eps[0]
    prompts = prompt_info(prompt_dir_of(cfg, "base_s3"))["prompts"]
    pub = ep["public"]
    seen, unseen = pub["seen_movies_names"], pub["unseen_movies_names"]
    pairs = [(i, (i + 7) % 20) for i in range(10)]
    state = {"t": 0}

    def policy(messages):                       # word-style state before every movie action; recommends the true best
        if messages[-1]["content"].startswith("Your question budget is exhausted"):
            return "<candidates>X</candidates>\n" + recommend_text(unseen[ep["best_unseen_idx"][0]])
        i, j = pairs[state["t"]]
        state["t"] += 1
        return "<check>Z: ok</check>\n<candidates>X, Y</candidates>\n" + question_text(seen[i], seen[j])

    monkeypatch.setattr(E, "generate_greedy", fake_gen(policy))
    rec = E.run_episode(None, None, [], cfg, prompts, ep, "word_elbo_eig_v2_student")
    assert rec["protocol"] == "s3" and len(rec["turns"]) == 10
    assert all(t["valid"] for t in rec["turns"]) and all(t["s3_foreign_tags"] == ["check", "candidates"] for t in rec["turns"])
    assert rec["success_at_10"] and rec["final_parse_success"] and rec["final_s3_had_foreign"] and rec["final_s3_foreign_tags"] == ["candidates"]
    assert rec["turns"][0]["transcript_assistant_text"].startswith("<check>Z: ok</check>\n<candidates>X, Y</candidates>\n<question>")
    assert E.record_complete(rec, "word_elbo_eig_v2_student") and "belief_by_turn" in rec["diagnostics"]
    # the same outputs under v1 are invalid (strict parser) -> serialisation confound only
    cfg_v1 = dict(cfg, condition_protocols={c: "v1" for c in cfg["conditions"]})
    state["t"] = 0
    rec_v1 = E.run_episode(None, None, [], cfg_v1, prompts, ep, "word_elbo_eig_v2_student")
    assert not any(t["valid"] for t in rec_v1["turns"]) and not rec_v1["final_parse_success"]
    # an own movie belief under s3 is still parsed as diagnostics (v2 path), a native-only question is untouched
    state["t"] = 0
    monkeypatch.setattr(E, "generate_greedy", fake_gen(lambda m: ("<belief>0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45</belief>\n" + question_text(seen[0], seen[1]))
                                                       if not m[-1]["content"].startswith("Your question budget") else recommend_text(unseen[0])))
    rec_b = E.run_episode(None, None, [], cfg, prompts, ep, "base_s3")
    assert rec_b["turns"][0]["valid"] and rec_b["turns"][0]["belief_ok"] and not rec_b["turns"][0]["s3_had_foreign"] and rec_b["final_parse_success"]
    from metrics import by_tie_group
    m = by_tie_group([rec, rec_b])
    assert m["overall"]["n_episodes"] == 2 and m["overall"]["valid_question_rate"] == 1.0
    pr = E.protocol_record(cfg)
    assert pr["protocols"]["s3"]["task"] == "movie" and set(pr["protocols"]) == {"v1", "v2", "s3"}
    assert E.protocol_record(cfg_v1) is E.PROTOCOL
    # the official-subset guard: limit must equal expected_rows for a subset
    full = yaml.safe_load(open(CONFIGS["movie"]))
    bad = dict(full, rows=dict(full["rows"], limit=1000))
    tmp = tmp_path / "bad.yaml"
    tmp.write_text(yaml.safe_dump(bad))
    with pytest.raises(RuntimeError):
        E.load_config(str(tmp))
    ok = tmp_path / "ok.yaml"
    ok.write_text(yaml.safe_dump(full))
    assert E.load_config(str(ok))["expected_rows"] == 400


@pytest.mark.skipif(not os.path.exists(os.path.join(EVAL_DIRS["word"], "s3_protocol.py")) or
                    "s3" not in open(os.path.join(EVAL_DIRS["word"], "model_loader.py")).read(), reason="word evaluator not yet patched for s3")
def test_word_s3_path(tmp_path, monkeypatch):
    E = load("word")
    from interactive_environment import load_episodes, prompt_info_frozen
    cfg = s3_config("word", tmp_path / "out")
    cfg["rows"] = dict(cfg["rows"], limit=2)
    cfg["expected_rows"] = 2
    ep = load_episodes(cfg)[0]
    prompts = prompt_info_frozen()["prompts"]
    vocab, secret = ep["vocab"], ep["secret_word"]
    order = [w for w in vocab if w != secret][:2] + [secret]
    state = {"t": 0}

    def policy(messages):                       # movie-style belief before every attempt
        w = order[min(state["t"], len(order) - 1)]
        state["t"] += 1
        return "<belief>0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8</belief>\n<attempt>" + w + "</attempt>"

    gen = lambda msgs, budget: fake_gen(policy)(None, None, msgs, budget, [])  # noqa: E731
    rec = E.run_episode(gen, cfg, prompts, ep, "movie_elbo_eig_v2_student", "s3")
    assert rec["protocol"] == "s3" and rec["solved"] and rec["attempts"] == 3
    assert all(t["valid"] and t["s3_foreign_tags"] == ["belief"] for t in rec["turns"])
    assert rec["turns"][0]["transcript_text"].startswith("<belief>") and rec["turns"][0]["transcript_text"].endswith("</attempt>")
    assert E.budget_of(cfg, "s3") == 1024
    from model_loader import protocol_of
    assert protocol_of(cfg, "base") == "s3" and protocol_of(cfg, "movie_elbo_eig_v2_student") == "s3"
    pr = E.protocol_record(cfg)
    assert pr["protocols"]["s3"]["task"] == "word"
