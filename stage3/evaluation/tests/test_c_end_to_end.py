"""CPU end-to-end tests of the Track C protocol ``c`` inside the Stage-2 evaluators (mock generation, no model, MTP_OFFLINE=1):
a canonical <state>/<action> output must parse as the native action (state lines -> the task's own scratchpad diagnostics),
be recorded with the c_* fields and protocol "c", be kept in the transcript as the canonical envelope, and the Track C prompt
(wrapper + <action> rewrites) must be the one rendered; a native-tag output is NOT accepted under c.

    MTP_OFFLINE=1 python -m pytest stage3/evaluation/tests/test_c_end_to_end.py -q -p no:cacheprovider
"""
import importlib
import os
import sys

import pytest
import yaml

STAGE2 = "/path/to/REPO_ROOT/stage2"
STAGE3 = "/path/to/REPO_ROOT/stage3"
EVAL_DIRS = {"circuit": f"{STAGE2}/circuit/hpc_bundle/evaluation", "movie": f"{STAGE2}/movie/hpc_bundle_movie/evaluation/official_v2",
             "word": f"{STAGE2}/word/hpc_bundle_word/evaluation/official"}
BUNDLES = {"circuit": f"{STAGE2}/circuit/hpc_bundle", "movie": f"{STAGE2}/movie/hpc_bundle_movie", "word": f"{STAGE2}/word/hpc_bundle_word"}
DRIVERS = {"circuit": "evaluate_official_circuit", "movie": "evaluate_official_movie", "word": "evaluate_official_word"}
CONFIGS = {"circuit": f"{STAGE3}/evaluation/configs/c_circuit_official300.yaml", "movie": f"{STAGE3}/evaluation/configs/c_movie_heldout_official1000.yaml",
           "movie_src": f"{STAGE3}/evaluation/configs/c_movie_source_official400.yaml", "word": f"{STAGE3}/evaluation/configs/c_word_official400.yaml"}
SHARED = ("interactive_environment", "s3_protocol", "c_protocol", "model_loader", "metrics", "sft_format", "sft_format_v2", "exact_eig_diagnostics",
          "particle_eig_diagnostics", "movie_task", "movie_environment", "master_trace_schema", "compare_multi_conditions", "report_multi_evaluation")
WRAPPER_HEAD = "You are solving a sequential information-seeking task."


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


def fake_gen(policy, seen_msgs):
    def gen(model, tok, messages, max_new_tokens, stop_ids):
        seen_msgs.append(messages)
        text = policy(messages)
        return {"text": text, "prompt_tokens": 10, "new_tokens": len(text.split()), "hit_stop": True, "truncated": False}
    return gen


def c_config(key, out_dir):
    cfg = yaml.safe_load(open(CONFIGS[key]))
    cfg["output_dir"] = str(out_dir)
    cfg["_config_path"] = CONFIGS[key]
    cfg["_config_sha256"] = "test"
    if key.startswith("movie"):
        cfg["diagnostics"] = dict(cfg["diagnostics"], n_particles=2000)
        cfg["rows"] = dict(cfg["rows"], limit=2)
        cfg["expected_rows"] = 2
    if key == "word":
        cfg["rows"] = dict(cfg["rows"], limit=2)
        cfg["expected_rows"] = 2
    return cfg


def test_circuit_c_path(tmp_path, monkeypatch):
    E = load("circuit")
    from interactive_environment import load_official_episodes, prompt_info
    cfg = c_config("circuit", tmp_path / "out")
    eps = load_official_episodes(os.path.join(BUNDLES["circuit"], cfg["official_manifest"]))
    pinfo = prompt_info(cfg["prompt_dir"])
    assert pinfo["template_sha256"] == cfg["expected_prompt_template_sha256"] and pinfo["prompts"]["instruction"].startswith(WRAPPER_HEAD)
    assert "<query>" not in pinfo["prompts"]["instruction"] and "<action>" in pinfo["prompts"]["last_turn"]
    prompts = pinfo["prompts"]
    ep = eps[0]
    truth = "".join(str(int(b)) for b in ep["theta_star"])
    names = "ABC"
    state = {"t": 0}
    seen = []

    def action_of(a):
        c, i = divmod(a, 8)
        return f"{names[c]}({(i >> 2) & 1},{(i >> 1) & 1},{i & 1})"

    def policy(messages):                       # canonical envelope, with a word-style state on even turns
        if messages[-1]["content"].startswith("Your query budget is exhausted"):
            return "<action>" + truth + "</action>"
        a = state["t"]
        state["t"] += 1
        st = "<state>\ncandidates: A B C\n</state>\n" if a % 2 == 0 else ""
        return st + "<action>" + action_of(a) + "</action>"

    monkeypatch.setattr(E, "generate_greedy", fake_gen(policy, seen))
    rec = E.run_episode(None, None, [], cfg, prompts, ep, "s3a_c_student")
    assert rec["protocol"] == "c" and len(rec["turns"]) == 18
    assert all(t["valid"] and not t["repeated"] for t in rec["turns"]), [t["valid"] for t in rec["turns"]]
    assert all(t["c_action_found"] for t in rec["turns"]) and rec["turns"][0]["c_state_present"] and not rec["turns"][1]["c_state_present"]
    assert rec["turns"][0]["c_unknown_state_keys"] == ["candidates"] and rec["turns"][0]["c_native_tags_found"] == []     # a state line is not a native tag
    assert rec["success_at_18"] and rec["final_parse_success"] and rec["final_c_action_found"] and rec["bit_accuracy_at_18"] == 1.0
    assert seen[0][0]["role"] == "system" and seen[0][0]["content"].startswith(WRAPPER_HEAD)
    assert seen[1][2]["content"] == "<state>\ncandidates: A B C\n</state>\n<action>A(0,0,0)</action>"     # the model's own output is the transcript
    # native tags are not accepted under c (the prompt asks for <action>)
    state["t"] = 0
    from sft_format import action_to_query_text
    monkeypatch.setattr(E, "generate_greedy", fake_gen(lambda m: (action_to_query_text(state.__setitem__("t", state["t"] + 1) or state["t"] - 1)
                                                                  if not m[-1]["content"].startswith("Your query budget") else "<guess>" + truth + "</guess>"), []))
    rec_n = E.run_episode(None, None, [], cfg, prompts, ep, "base")
    assert not any(t["valid"] for t in rec_n["turns"]) and not rec_n["final_parse_success"]
    assert all(not t["c_action_found"] and t["c_native_tags_found"] == ["query"] for t in rec_n["turns"])
    pr = E.protocol_record(cfg)
    assert set(pr["protocols"]) == {"v1", "c"} and pr["protocols"]["c"]["task"] == "circuit" and pr["protocols"]["c"]["strict"] is True
    from model_loader import budgets_of, protocol_of
    assert protocol_of(cfg, "base") == "c" and budgets_of(cfg, "s3a_c_student") == {"query_max_new_tokens": 256, "final_max_new_tokens": 128}
    from metrics import aggregate
    agg = aggregate([rec, rec_n])
    assert agg["n_episodes"] == 2 and agg["valid_query_rate"] == 0.5


@pytest.mark.parametrize("key", ["movie", "movie_src"])
def test_movie_c_path(tmp_path, monkeypatch, key):
    E = load("movie")
    from interactive_environment import load_episodes, prompt_info
    from model_loader import prompt_dir_of
    from sft_format_v2 import belief_text, scores_from_belief, scores_text
    cfg = c_config(key, tmp_path / "out")
    ep = load_episodes(cfg)[0]
    pinfo = prompt_info(prompt_dir_of(cfg, "base_c"))
    assert pinfo["template_sha256"] == cfg["expected_prompt_template_sha256"]["c"] and pinfo["prompts"]["instruction"].startswith(WRAPPER_HEAD)
    assert "<question>" not in pinfo["prompts"]["instruction"] and "<recommend>" not in pinfo["prompts"]["last_turn"]
    if key == "movie_src":
        assert "belief:" in pinfo["prompts"]["instruction"] and "scores:" in pinfo["prompts"]["last_turn"]
    else:
        assert "belief" not in pinfo["prompts"]["instruction"]
    prompts = pinfo["prompts"]
    pub = ep["public"]
    seen_titles, unseen = pub["seen_movies_names"], pub["unseen_movies_names"]
    pairs = [(i, (i + 7) % 20) for i in range(10)]
    belief = [0.45] * 8
    state = {"t": 0}
    seen = []

    def policy(messages):
        if messages[-1]["content"].startswith("Your question budget is exhausted"):
            sc = scores_from_belief(belief, pub["unseen_movies_attribute_scores"])
            return ("<state>\nbelief: " + belief_text(belief)[8:-9] + "\nscores: " + scores_text(unseen, sc)[8:-9] + "\n</state>\n<action>"
                    + unseen[ep["best_unseen_idx"][0]] + "</action>")
        i, j = pairs[state["t"]]
        state["t"] += 1
        return "<state>\nbelief: " + belief_text(belief)[8:-9] + "\n</state>\n<action>Would you prefer watching " + seen_titles[i] + " over " + seen_titles[j] + "?</action>"

    monkeypatch.setattr(E, "generate_greedy", fake_gen(policy, seen))
    rec = E.run_episode(None, None, [], cfg, prompts, ep, next(c for c in cfg["conditions"] if c != "base_c"))
    assert rec["protocol"] == "c" and len(rec["turns"]) == 10 and all(t["valid"] for t in rec["turns"])
    assert all(t["belief_ok"] and t["c_state_keys"] == ["belief"] and t["c_action_found"] for t in rec["turns"])
    assert rec["turns"][0]["transcript_assistant_text"] == "<state>\nbelief: 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45\n</state>\n<action>Would you prefer watching " + seen_titles[0] + " over " + seen_titles[7] + "?</action>"
    assert rec["turns"][0]["raw_equals_canonical"]
    assert rec["success_at_10"] and rec["final_parse_success"] and rec["final_belief_ok"] and rec["scores_ok"] and rec["final_c_action_found"]
    assert rec["final_c_state_keys"] == ["belief", "scores"] and rec["recommend_is_argmax_of_scores"] is not None
    assert "belief_by_turn" in rec["diagnostics"] and rec["diagnostics"]["belief_by_turn"][0] == [0.45] * 8
    assert seen[0][0]["content"].startswith(WRAPPER_HEAD) and seen[1][2]["content"].startswith("<state>\nbelief:")
    assert E.record_complete(rec, next(c for c in cfg["conditions"] if c != "base_c"))
    # a native <question> under c is invalid; a bare <action> without state is valid (state optional)
    state["t"] = 0
    monkeypatch.setattr(E, "generate_greedy", fake_gen(lambda m: ("<question>Would you prefer watching " + seen_titles[0] + " over " + seen_titles[1] + "?</question>")
                                                       if not m[-1]["content"].startswith("Your question budget") else "<action>" + unseen[0] + "</action>", []))
    rec_n = E.run_episode(None, None, [], cfg, prompts, ep, "base_c")
    assert not any(t["valid"] for t in rec_n["turns"]) and all(t["c_native_tags_found"] == ["question"] for t in rec_n["turns"])
    assert rec_n["final_parse_success"] and not rec_n["final_c_state_present"]
    pr = E.protocol_record(cfg)
    assert set(pr["protocols"]) == {"v1", "v2", "c"} and pr["protocols"]["c"]["task"] == "movie"
    from metrics import by_tie_group
    m = by_tie_group([rec, rec_n])
    assert m["overall"]["n_episodes"] == 2


def test_word_c_path(tmp_path, monkeypatch):
    E = load("word")
    from interactive_environment import load_episodes
    from stage2_word_guess.common import prompt_info as prompt_info_path
    cfg = c_config("word", tmp_path / "out")
    ep = load_episodes(cfg)[0]
    pc = prompt_info_path(cfg["prompt_file_c"])
    assert pc["template_sha256"] == cfg["expected_prompt_template_sha256"] and pc["text"].startswith(WRAPPER_HEAD) and "<attempt>" not in pc["text"]
    prompts = {"text": pc["text"]}
    vocab, secret = ep["vocab"], ep["secret_word"]
    order = [w for w in vocab if w != secret][:2] + [secret]
    state = {"t": 0}
    seen = []

    def spell(w):
        return " ".join(w)

    def policy(messages):
        t = min(state["t"], len(order) - 1)
        state["t"] += 1
        w = order[t]
        cands = "candidates: " + ", ".join(spell(x) for x in order[t:])
        if t == 0:
            return "<state>\n" + cands + "\n</state>\n<action>" + w + "</action>"
        prev = order[t - 1]
        fb = "feedback: " + ", ".join(f"{ch} grey" for ch in prev)
        ck = "check: " + "; ".join(f"{spell(x)}: ok" for x in order[t:])
        return "<state>\n" + fb + "\n" + ck + "\n" + cands + "\n</state>\n<action>" + w + "</action>"

    gen = lambda msgs, budget: fake_gen(policy, seen)(None, None, msgs, budget, [])  # noqa: E731
    rec = E.run_episode(gen, cfg, prompts, ep, "s3b_c_student", "c")
    assert rec["protocol"] == "c" and rec["solved"] and rec["attempts"] == 3
    assert all(t["valid"] and t["c_action_found"] and t["candidates_ok"] for t in rec["turns"])
    assert rec["turns"][0]["c_state_keys"] == ["candidates"] and rec["turns"][1]["c_state_keys"] == ["feedback", "check", "candidates"]
    assert rec["turns"][1]["feedback_tag_present"] and rec["turns"][1]["check_tag_present"] and rec["turns"][1]["v2_format_ok"]
    assert rec["turns"][0]["transcript_text"].startswith("<state>\ncandidates: ") and rec["turns"][0]["transcript_text"].endswith("</state>\n<action>" + order[0] + "</action>")
    assert seen[0][0]["role"] == "user" and seen[0][0]["content"].startswith(WRAPPER_HEAD) and "[" + ", ".join(vocab) + "]" in seen[0][0]["content"]
    assert seen[1][1]["content"] == rec["turns"][0]["transcript_text"]
    assert E.budget_of(cfg, "c") == 1024
    from model_loader import protocol_of
    assert protocol_of(cfg, "base") == "c" and protocol_of(cfg, "s3b_c_student") == "c"
    # the LAST <action> rule (frozen word policy) + a native <attempt> is not accepted
    state["t"] = 0
    gen2 = lambda msgs, budget: {"text": "<action>" + order[0] + "</action> no wait <action>" + secret + "</action>", "prompt_tokens": 1, "new_tokens": 1, "truncated": False}  # noqa: E731
    rec2 = E.run_episode(gen2, cfg, prompts, ep, "base", "c")
    assert rec2["solved"] and rec2["attempts"] == 1 and rec2["turns"][0]["c_action_anywhere"]
    gen3 = lambda msgs, budget: {"text": "<attempt>" + secret + "</attempt>", "prompt_tokens": 1, "new_tokens": 1, "truncated": False}  # noqa: E731
    rec3 = E.run_episode(gen3, cfg, prompts, ep, "base", "c")
    assert not rec3["solved"] and not any(t["valid"] for t in rec3["turns"]) and rec3["turns"][0]["c_native_tags_found"] == ["attempt"]
    pr = E.protocol_record(cfg)
    assert set(pr["protocols"]) == {"v1", "v2", "c"} and pr["protocols"]["c"]["strict"] is False
