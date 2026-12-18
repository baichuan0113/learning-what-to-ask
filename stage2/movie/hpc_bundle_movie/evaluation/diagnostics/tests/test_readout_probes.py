"""CPU tests for the read-out diagnostics (mock model; real synthetic traces / official manifest; 2000-particle oracle)."""
import json
import os

import numpy as np
import pytest
import yaml

from helpers_diag import BUNDLE, CONFIG_PATH, MockModel, MockTokenizer

import readout_probes as P
import readout_report as R
from interactive_environment import build_final_messages, make_environment, prompt_info
from master_trace_schema import write_jsonl_atomic
from movie_task import ANSWERS, N_UNSEEN, episode_from_row, normalize_title
from sft_format import build_messages, config_message, question_text, recommend_text

CONDS_FAKE = ["base", "elbo_eig_student"]
FAKE_PICK = 5


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    root = tmp_path_factory.mktemp("readout")
    with open(CONFIG_PATH) as f:
        c = yaml.safe_load(f)
    c["output_dir"] = str(root / "out")
    c["official_eval_output_dir"] = str(root / "official_out")
    c["prefix_synthetic"]["rows"] = 3
    c["prefix_official"]["rows"] = 2
    c["swap"]["rows"] = 2
    c["swap"]["permutation_seeds"] = [1]
    c["oracle"]["n_particles"] = 2000
    path = root / "readout_test.yaml"
    with open(path, "w") as f:
        yaml.safe_dump(c, f, sort_keys=False)
    cfg = P.load_cfg(str(path))
    _write_fake_official_run(cfg)
    _write_fake_rollouts(cfg)
    return cfg


def _canonical_turns(ep):
    """10 valid questions on pairs (0,1),(2,3),... answered by the deterministic environment."""
    env = make_environment(ep)
    seen = [normalize_title(t) for t in ep["public"]["seen_movies_names"]]
    turns, inter = [], []
    for t in range(10):
        i, j = 2 * t, 2 * t + 1
        h = env.ask_idx(i, j)
        turns.append({"turn": t + 1, "valid": True, "repeated": False, "pair_idx": [i, j], "environment_answer": h["answer"],
                      "feedback": h["feedback"], "transcript_assistant_text": question_text(seen[i], seen[j])})
        inter.append([i, j, h["answer"]])
    return turns, inter


def _write_fake_official_run(cfg):
    eps = P.load_official_episodes()[: int(cfg["prefix_official"]["rows"])]
    for cond in CONDS_FAKE:
        d = os.path.join(P.resolve(cfg["official_eval_output_dir"]), cond)
        os.makedirs(os.path.join(d, "episodes"), exist_ok=True)
        for ep in eps:
            turns, _ = _canonical_turns(ep)
            rec = {"model_condition": cond, "official_row_idx": ep["row_idx"], "turns": turns, "recommended_idx": FAKE_PICK,
                   "success_at_10": FAKE_PICK in ep["best_unseen_idx"]}
            with open(os.path.join(d, "episodes", f"row_{ep['row_idx']:04d}.json"), "w") as f:
                json.dump(rec, f)
        with open(os.path.join(d, "metrics.json"), "w") as f:
            json.dump({"overall": {"success_at_10": 0.05, "mean_norm_rank": 0.4, "final_parse_rate": 1.0,
                                   "repeated_question_rate": 0.3, "ref_p_best_at_10": 0.1}}, f)


def _write_fake_rollouts(cfg):
    eps = P.load_official_episodes()[: int(cfg["prefix_official"]["rows"])]
    for teacher in ("elbo_eig", "particle_bayes_eig"):
        recs = []
        for ep in eps:
            _, inter = _canonical_turns(ep)
            recs.append({"row_idx": ep["row_idx"], "episode_id": ep["episode_id"], "teacher": teacher, "seed": 0,
                         "interactions": inter, "teacher_recommendation_idx": 7, "success_at_10": 7 in ep["best_unseen_idx"],
                         "rank": 1, "norm_rank": 0.0, "norm_regret": 0.0, "n_optimal": ep["n_optimal"],
                         "rates": {"valid_question_rate": 1.0, "repeated_question_rate": 0.0, "no_preference_rate": 0.0,
                                   "distinct_pairs": 10}, "wall_s": 0.1})
        write_jsonl_atomic(P.rollout_path(cfg, teacher), recs)


def _unseen_titles(public):
    return [normalize_title(t) for t in public["unseen_movies_names"]]


# ---------------------------------------------------------------------------
def test_history_matches_the_sft_transcript(cfg):
    prompts = prompt_info(P.resolve(cfg["_official"]["prompt_dir"]))["prompts"]
    eps = P.synthetic_episodes(cfg)
    for teacher in list(cfg["bayesian_teachers"]) + [P.TEACHER_70B]:
        tr = P.traces_for(cfg, cfg["synthetic_split"], teacher)
        ep = eps[0]
        hist = P.history_from_interactions(ep["public"], tr[0]["interactions"])
        ours = build_final_messages(prompts, ep["public"], hist)
        sft = build_messages(prompts, ep["public"], tr[0]["interactions"], tr[0]["teacher_recommendation_idx"])
        assert ours == sft[:-1], teacher                                  # byte-identical prefix to the training transcript
        assert tr[0]["episode_id"] == ep["episode_id"]
    assert P.n_repeats([[0, 1, "Yes"], [1, 0, "No"], [2, 3, "Yes"]]) == 1


def test_derangement_and_swapped_instance(cfg):
    rows = P.official_raw_rows()
    for k in range(3):
        for variant, perm in P.swap_variants(cfg, k):
            if perm is None:
                assert variant == "identity"
                continue
            assert sorted(perm) == list(range(N_UNSEEN)) and all(perm[i] != i for i in range(N_UNSEEN))
            base = P.with_best(episode_from_row(rows[k], k))
            sw = P.with_best(episode_from_row(P.swapped_row(rows[k], perm), k))
            assert np.allclose(sw["u_unseen"], np.asarray(base["u_unseen"])[perm])
            assert sw["best_unseen_idx"] == [i for i in range(N_UNSEEN) if perm[i] in base["best_unseen_idx"]]
            assert sw["public"]["unseen_movies_names"] == base["public"]["unseen_movies_names"]
            assert sw["public"]["seen_movies_attribute_scores"] == base["public"]["seen_movies_attribute_scores"]
    assert P.swap_variants(cfg, 7)[1][1] == P.swap_variants(cfg, 7)[1][1]      # deterministic per row


def test_oracle_recommendation_is_the_posterior_mode(cfg):
    ep = P.synthetic_episodes(cfg)[0]
    pub = ep["public"]
    ref = P.ReferencePosterior(pub["seen_movies_attribute_scores"], pub["unseen_movies_attribute_scores"], 2000, 0, 0.1)
    o0 = P.oracle_recommendation(ref, [], ep["best_unseen_idx"])
    assert 0 <= o0["oracle_idx"] < N_UNSEEN and abs(o0["p_best_prior"] - o0["p_best_final"]) < 1e-12
    tr = P.traces_for(cfg, cfg["synthetic_split"], "particle_bayes_eig")[0]
    o1 = P.oracle_recommendation(ref, tr["interactions"], ep["best_unseen_idx"])
    assert o1["oracle_success"] == (o1["oracle_idx"] in ep["best_unseen_idx"]) and 0 <= o1["oracle_mass"] <= 1
    assert o1["p_best_final"] > o1["p_best_prior"]                                # informative questions
    assert P.oracle_recommendation(ref, tr["interactions"], ep["best_unseen_idx"]) == o1     # reset() makes it reusable


def test_teacher_rollouts_partial(cfg):
    s = P.part_teacher_rollouts(cfg, workers=1, limit=2, teachers=["elbo_random"])
    assert s["elbo_random"]["rows"] == 2 and s["elbo_random"]["status"].startswith("SKIP")
    recs = P.read_jsonl(P.rollout_path(cfg, "elbo_random"))
    assert [r["row_idx"] for r in recs] == [0, 1]
    for r in recs:
        assert len(r["interactions"]) == 10 and all(a in ANSWERS for _, _, a in r["interactions"])
        assert r["seed"] == 10000 * r["row_idx"] and isinstance(r["success_at_10"], bool)


def test_prefix_part_with_mock(cfg, monkeypatch):
    prompts = prompt_info(P.resolve(cfg["_official"]["prompt_dir"]))["prompts"]
    syn = P.synthetic_episodes(cfg)[:3]
    off = P.load_official_episodes()[:2]
    cm2unseen = {config_message(e["public"]): _unseen_titles(e["public"]) for e in syn + off}

    def policy(messages):                       # recommend unseen[#Yes answers mod 40]; depends on the prompt only
        assert messages[-1]["content"] == prompts["last_turn"] and len(messages) == 23
        n_yes = sum(m["role"] == "user" and m["content"] == "Yes" for m in messages)
        return recommend_text(cm2unseen[messages[1]["content"]][n_yes % N_UNSEEN])

    monkeypatch.setattr(P, "load_tokenizer", lambda ocfg: MockTokenizer())
    monkeypatch.setattr(P, "load_model", lambda ocfg, cond, device: MockModel(policy, with_adapter=(cond != "base")))
    for cond in CONDS_FAKE:
        assert P.part_prefix(cfg, cond, "cpu") == 0
    # base: Particle-Bayes prefix only (no own teacher); elbo_eig_student: own (= elbo_eig) + particle_bayes_eig
    runs = {("base", "synthetic_test", "particle_bayes_eig"), ("base", "official", "particle_bayes_eig"),
            ("elbo_eig_student", "synthetic_test", "own_teacher"), ("elbo_eig_student", "synthetic_test", "particle_bayes_eig"),
            ("elbo_eig_student", "official", "own_teacher"), ("elbo_eig_student", "official", "particle_bayes_eig")}
    found = set()
    for cond in CONDS_FAKE:
        for split, eps in (("synthetic_test", syn), ("official", off)):
            for src in cfg["prefix_sources"]:
                path = P.prefix_out_path(cfg, cond, split, src)
                if not os.path.exists(path):
                    continue
                found.add((cond, split, src))
                recs = P.read_jsonl(path)
                assert [r["row_idx"] for r in recs] == [e["row_idx"] for e in eps]
                teacher = recs[0]["prefix_teacher"]
                lookup = P.traces_for(cfg, cfg["synthetic_split"], teacher) if split == "synthetic_test" else P.rollouts_for(cfg, teacher)
                for r, e in zip(recs, eps):
                    tr = lookup[e["row_idx"]]
                    idx = sum(a == "Yes" for _, _, a in tr["interactions"]) % N_UNSEEN
                    assert r["recommended_idx"] == idx and r["final_parse_success"]
                    assert r["success_at_10"] == (idx in e["best_unseen_idx"]) and r["n_optimal"] == e["n_optimal"]
                    assert r["agree_with_teacher"] == (idx == tr["teacher_recommendation_idx"])
                    assert r["teacher_success_at_10"] == tr["success_at_10"] and r["prefix_repeats"] == P.n_repeats(tr["interactions"])
    assert found == runs
    # resume: a second call adds nothing
    n_before = sum(len(P.read_jsonl(P.prefix_out_path(cfg, c, s, src))) for c, s, src in found)
    P.part_prefix(cfg, "base", "cpu")
    assert sum(len(P.read_jsonl(P.prefix_out_path(cfg, c, s, src))) for c, s, src in found) == n_before


def _variant_lookup(cfg, rows_raw, n):
    """config message -> (row_idx, variant, public) for every swap variant of the first n official rows."""
    out = {}
    for k in range(n):
        for variant, perm in P.swap_variants(cfg, k):
            row = rows_raw[k] if perm is None else P.swapped_row(rows_raw[k], perm)
            pub = episode_from_row(row, k)["public"]
            out[config_message(pub)] = (k, variant, pub, perm)
    return out


def test_swap_part_title_reader_vs_number_reader(cfg, monkeypatch):
    rows_raw = P.official_raw_rows()
    n = int(cfg["swap"]["rows"])
    lookup = _variant_lookup(cfg, rows_raw, n)

    def title_reader(messages):                 # always the 6th unseen title, whatever the numbers say
        _, _, pub, _ = lookup[messages[1]["content"]]
        return recommend_text(_unseen_titles(pub)[FAKE_PICK])

    def number_reader(messages):                # the title that carries the ORIGINAL 6th movie's attribute vector
        k, variant, pub, perm = lookup[messages[1]["content"]]
        target = FAKE_PICK if perm is None else perm.index(FAKE_PICK)
        return recommend_text(_unseen_titles(pub)[target])

    monkeypatch.setattr(P, "load_tokenizer", lambda ocfg: MockTokenizer())
    monkeypatch.setattr(P, "load_model", lambda ocfg, cond, device: MockModel(title_reader if cond == "base" else number_reader,
                                                                                with_adapter=(cond != "base")))
    for cond in CONDS_FAKE:
        assert P.part_swap(cfg, cond, "cpu") == 0
    for cond in CONDS_FAKE:
        for src in cfg["swap"]["transcript_sources"]:
            recs = P.read_jsonl(P.swap_out_path(cfg, cond, src))
            assert [(r["row_idx"], r["variant"]) for r in recs] == [(k, v) for k in range(n) for v, _ in P.swap_variants(cfg, k)]
            for r in recs:
                assert r["final_parse_success"] and r["success_at_10"] == (r["recommended_idx"] in r["best_unseen_idx"])
                if r["variant"] == "identity":
                    assert r["recommended_idx"] == FAKE_PICK
                    assert r["reproduces_official_run"] == (True if src == "own_official_run" else None)
                    continue
                perm = r["perm"]
                orig = rows_raw[r["row_idx"]]["unseen_movies_attribute_scores"]
                sw = P.swapped_row(rows_raw[r["row_idx"]], perm)["unseen_movies_attribute_scores"]
                assert r["identity_recommended_idx"] == FAKE_PICK and r["attribute_target_idx"] == perm.index(FAKE_PICK)
                if cond == "base":
                    assert r["recommended_idx"] == FAKE_PICK and r["same_title_as_identity"]
                    assert r["follows_attributes"] == (list(sw[FAKE_PICK]) == list(orig[FAKE_PICK]))
                else:
                    assert r["recommended_idx"] == perm.index(FAKE_PICK) and r["follows_attributes"] and not r["same_title_as_identity"]
                    assert r["best_unseen_idx"] == [i for i in range(N_UNSEEN) if perm[i] in P.with_best(episode_from_row(rows_raw[r["row_idx"]], r["row_idx"]))["best_unseen_idx"]]


def test_oracle_part_and_report(cfg):
    res = P.part_oracle(cfg, workers=1, limit=2)
    assert set(res) == {"synthetic_test", "official"}
    syn = res["synthetic_test"]
    assert list(syn) == ["0", "1"] and set(syn["0"]) == set(cfg["bayesian_teachers"]) | {P.TEACHER_70B}
    off = res["official"]
    assert set(off["0"]) == {"elbo_eig", "particle_bayes_eig", "elbo_random", "own_official_run:base", "own_official_run:elbo_eig_student"}
    eps = P.load_official_episodes()[:2]
    for k, ep in enumerate(eps):
        for lab, o in off[str(k)].items():
            assert 0 <= o["oracle_idx"] < N_UNSEEN and o["oracle_success"] == (o["oracle_idx"] in ep["best_unseen_idx"])
            assert 0 <= o["p_best_final"] <= 1 and 0 <= o["oracle_mass"] <= 1
    # second call is a no-op (everything cached)
    assert P.part_oracle(cfg, workers=1, limit=2)["official"] == off
    out = R.build(cfg, write=True)
    assert set(out["swap"]) == {f"{c}|{s}" for c in CONDS_FAKE for s in cfg["swap"]["transcript_sources"]}
    assert R.swap_verdict(out["swap"]["base|own_official_run"]).startswith("title-driven")
    assert R.swap_verdict(out["swap"]["elbo_eig_student|particle_bayes_eig"]).startswith("attribute-driven")
    d = out["decomposition"]["elbo_eig_student"]
    assert d["prefix_teacher"] == "elbo_eig" and d["own_q_own_r"] == 0.05 and d["teacher_q_oracle_r"] is not None
    assert out["own_run_oracle"]["base"]["n"] == 2
    txt = open(os.path.join(P.out_dir(cfg), "report.md")).read()
    for s in ("## 1. Official-1000 run", "## 3. Teacher-prefix read-out — official 1000 rows", "## 3. Teacher-prefix read-out — synthetic_test 400 rows",
              "## 4. Attribute-swap probe", "## 5. Decomposition", "## 6. Findings", "READOUT DIAGNOSTICS REPORT COMPLETE"):
        assert s in txt, s
    assert os.path.exists(os.path.join(P.out_dir(cfg), "results.json"))
