"""Plan section 21 (M-T70) tests: frozen inputs, legal-string sets, teacher-visible information, environment
correctness, Master Trace shape, fallback policy, parts/resume/merge and the real CLIs (CPU, mock teacher)."""
import copy
import json
import os

import numpy as np
import pytest

from teacher_70b.tests.conftest import TEST_PARTICLES, dump_cfg, mock_teacher  # noqa: F401


def test_70b_config_points_to_the_frozen_inputs(cfg, prompts):
    from common import resolve
    from master_trace_schema import bank_info
    assert cfg["teacher_name"] == "llama31_70b_instruct" and cfg["teacher_model"] == "meta-llama/Llama-3.1-70B-Instruct"
    assert cfg["bank"].rstrip("/").endswith("episode_bank_main")
    assert bank_info(resolve(cfg["bank"]))["bank_manifest_hash"] == cfg["expected_bank_manifest_sha256"]
    assert prompts["template_sha256"] == cfg["expected_prompt_template_sha256"]
    assert cfg["splits"] == ["train", "val", "synthetic_test"] and cfg["sft_splits"] == ["train", "val"]
    assert cfg["user_model"] == "deterministic" and cfg["question_budget"] == 10 and float(cfg["no_preference_eps"]) == 0.0
    d, e = cfg["decoding"], cfg["engine"]
    assert d["do_sample"] is False and float(d["temperature"]) == 0.0 and int(d["seed"]) == 0
    assert d["question_constraint"] == "choice" and d["final_constraint"] == "choice"
    assert e["dtype"] == "bfloat16" and e["constraint_engine"] == "trie_logits_processor" and int(e["tensor_parallel_size"]) == 4
    assert cfg["reference_teacher"] == "elbo_eig" and set(cfg["reference_teachers"]) == {"elbo_eig", "elbo_random", "elbo_unc", "particle_bayes_eig"}


def test_legal_question_and_recommendation_sets(raw_train):
    from movie_task import ALL_PAIRS, normalize_title, public_view
    from sft_format import parse_question, parse_recommendation, question_text
    from structured_decoding import (N_ORDERED_PAIRS, classify_question, classify_recommendation, constraint_for_final,
                                     constraint_for_question, legal_question_map, legal_recommend_map,
                                     question_is_legal, recommendation_is_legal)
    pub = public_view(raw_train[0])
    seen = [normalize_title(t) for t in pub["seen_movies_names"]]
    unseen = [normalize_title(t) for t in pub["unseen_movies_names"]]
    m = legal_question_map(seen, set())
    assert len(m) == N_ORDERED_PAIRS == 380 and len(set(m.values())) == 380
    for s, (i, j) in m.items():
        assert i != j and parse_question(s, seen) == (seen[i], seen[j]) and s == question_text(seen[i], seen[j])
    asked = {(0, 1), (5, 9)}
    m2 = legal_question_map(seen, asked)
    assert len(m2) == 380 - 4 and all((min(i, j), max(i, j)) not in asked for i, j in m2.values())
    con = constraint_for_question("choice", seen, asked)
    assert set(con) == {"choice"} and con["choice"] == list(m2)
    assert constraint_for_question("none", seen, asked) is None
    with pytest.raises(ValueError):
        constraint_for_question("json", seen, asked)
    with pytest.raises(RuntimeError):
        constraint_for_question("choice", seen, set(ALL_PAIRS))
    s = next(iter(m2))
    c = classify_question(s, seen, asked)
    assert c["in_legal_set"] and c["canonical"] and c["valid"] and not c["repeated"] and (c["i"], c["j"]) == m2[s]
    assert classify_question("  " + s + "\n", seen, asked)["in_legal_set"] and question_is_legal(s, seen, asked)
    rep = classify_question(question_text(seen[1], seen[0]), seen, asked)          # asked pair, other order
    assert rep["valid"] and rep["repeated"] and not rep["in_legal_set"] and rep["canonical"]
    bad = classify_question("<question>Would you prefer watching Nope over Nada?</question>", seen, asked)
    assert not bad["valid"] and not bad["in_legal_set"] and bad["i"] is None
    assert not classify_question("free text", seen, asked)["valid"]
    assert not classify_question(question_text(seen[3], seen[3]), seen, asked)["valid"]
    rm = legal_recommend_map(unseen)
    assert len(rm) == 40 and constraint_for_final("choice", unseen) == {"choice": list(rm)}
    for s, k in rm.items():
        assert parse_recommendation(s) == unseen[k] and recommendation_is_legal(s, unseen)
    assert constraint_for_final("none", unseen) is None
    c = classify_recommendation(next(iter(rm)), unseen)
    assert c["in_legal_set"] and c["idx"] == 0 and c["canonical"]
    c = classify_recommendation("<recommend>Not A Movie</recommend>", unseen)
    assert not c["valid"] and c["idx"] is None and not c["in_legal_set"]
    assert not classify_recommendation("garbage", unseen)["valid"]


def test_prompt_shows_only_public_information(mini_cfg, prompts, raw_train):
    from generate_70b_master_traces import EpisodeState, apply_question_output, final_requests, question_requests
    from master_trace_schema import PRIVATE_FIELDS
    from movie_task import utilities
    from validate_sft_dataset import FORBIDDEN_WORDS, _theta_strings
    raw = raw_train[0]
    s = EpisodeState(0, raw, "train", mini_cfg)
    theta = raw["theta_star"]
    u_seen = utilities(theta, raw["seen_movies_attribute_scores"])
    u_unseen = utilities(theta, raw["unseen_movies_attribute_scores"])
    low_ins = (prompts["instruction"] + prompts["last_turn"]).lower()
    mock = mock_teacher(policy="first", final="first")
    texts = []
    for t in range(1, 11):
        req = question_requests(prompts, [s], mini_cfg["decoding"])[0]
        assert set(req["constraint"]) == {"choice"} and int(req["max_tokens"]) == int(mini_cfg["decoding"]["question_max_tokens"])
        assert all(c.startswith("<question>") for c in req["constraint"]["choice"])
        assert [m["role"] for m in req["messages"][:2]] == ["system", "user"] and req["messages"][-1]["role"] == "user"
        assert not any(f'"{k}"' in json.dumps(req) for k in PRIVATE_FIELDS)
        texts.append("\n".join(m["content"] for m in req["messages"]))
        apply_question_output(s, t, mock.generate([req])[0], 1.0)
    req = final_requests(prompts, [s], mini_cfg["decoding"])[0]
    assert set(req["constraint"]) == {"choice"} and len(req["constraint"]["choice"]) == 40
    assert req["messages"][-1]["content"] == prompts["last_turn"]
    texts.append("\n".join(m["content"] for m in req["messages"]))
    for text in texts:
        assert not any(x in text for x in _theta_strings(theta))
        for u in list(u_seen) + list(u_unseen):
            assert f"{u:.4f}" not in text and f"{u:.3f}" not in text
        for w in FORBIDDEN_WORDS:
            assert w.lower() not in text.lower() or w.lower() in low_ins, w


def test_mock_rollout_is_legal_and_follows_the_d1_environment(mock_records, mini_cfg, bank, prompts):
    from common import SCHEMA_VERSION
    from master_trace_schema import REQUIRED_FIELDS, SEED_STRIDE, STAGE1_METRICS
    from movie_task import answer_for_pair, normalize_title, utilities
    from sft_format import question_text, recommend_text
    assert len(mock_records) == mini_cfg["_n"]["train"]
    for r in mock_records:
        assert not [k for k in REQUIRED_FIELDS if k not in r]
        assert r["schema_version"] == SCHEMA_VERSION and r["question_budget"] == 10 and r["teacher"] == mini_cfg["teacher_name"]
        assert r["teacher_model"] == mini_cfg["teacher_model"] and r["teacher_revision"] == mini_cfg["teacher_revision"]
        assert r["teacher_seed"] == 0 and r["stage1_model_name"] is None and r["tau_user"] is None
        assert r["bank_manifest_hash"] == bank["bank_manifest_hash"] and r["prompt_template_sha256"] == prompts["template_sha256"]
        assert r["rollout_seed"] == SEED_STRIDE * r["row_idx"] and r["replicate_id"] == 0
        assert len(r["turns"]) == 10 == len(r["interactions"]) and r["n_invalid_questions"] == 0 and r["n_repeated_questions"] == 0
        seen = [normalize_title(t) for t in r["seen_movies_names"]]
        unseen = [normalize_title(t) for t in r["unseen_movies_names"]]
        u_seen = utilities(r["theta_star"], r["seen_movies_attribute_scores"])
        pairs = set()
        for k, ((i, j, ans), t) in enumerate(zip(r["interactions"], r["turns"])):
            assert t["valid"] and not t["repeated"] and t["in_legal_set"] and t["raw_is_canonical"] and t["turn"] == k + 1
            assert t["raw_teacher_output"] == question_text(seen[i], seen[j]) and (t["i"], t["j"]) == (i, j)
            assert ans == answer_for_pair(u_seen[i], u_seen[j], 0.0) == t["answer"] == t["feedback"]
            assert r["pair_utilities"][k] == [pytest.approx(u_seen[i]), pytest.approx(u_seen[j])]
            assert t["n_legal_strings"] == 380 - 2 * k
            pairs.add((min(i, j), max(i, j)))
        assert len(pairs) == 10 and r["rates"]["distinct_pairs"] == 10 and r["rates"]["valid_question_rate"] == 1.0
        k = r["teacher_recommendation_idx"]
        assert 0 <= k < 40 and r["final_parse_success"] and r["final_in_legal_set"]
        assert r["raw_final_output"] == recommend_text(unseen[k]) and r["teacher_recommendation_title"] == unseen[k]
        assert r["raw_outputs"] == [t["raw_teacher_output"] for t in r["turns"]] + [r["raw_final_output"]] and r["raw_outputs_canonical"]
        mb = r["metrics_by_turn"]
        assert all(len(mb[m]) == 11 for m in STAGE1_METRICS) and r["theta_hat_by_turn"] == [None] * 11
        assert mb["top1"][10] == float(r["top1_stage1_at_10"]) and mb["regret"][10] == pytest.approx(r["norm_regret_at_10"])
        assert all(v is None for m in STAGE1_METRICS for v in mb[m][:10])
        assert all(mb[m][10] is None for m in STAGE1_METRICS if m not in ("top1", "regret"))
        assert r["teacher_config"]["belief"] is None and r["teacher_config"]["decoding"] == "greedy"
        assert r["teacher_config"]["constraint"] == "legal_string_trie"
        d = r["diagnostics"]
        assert len(d["ref_p_best_by_turn"]) == 11 and len(d["ref_eig_optimal_by_query"]) == 10
        assert d["ref_config"]["n_particles"] == TEST_PARTICLES and all(v >= 0 for v in d["ref_eig_regret_nats_by_query"])
    # the EIG mock shares the reference posterior (same particles, seed, tau), so it is (near-)EIG-optimal
    opt = [x for r in mock_records for x in r["diagnostics"]["ref_eig_optimal_by_query"]]
    assert np.mean(opt) >= 0.9, np.mean(opt)
    assert all(r["diagnostics"]["ref_eig_regret_nats_by_query"][0] < 1e-4 for r in mock_records)


def test_fallback_none_records_invalid_questions_and_malformed_finals(mini_cfg, bank, prompts, raw_train):
    """Unconstrained decoding goes through the frozen strict parsers and the environment's invalid rule -- no retries."""
    from generate_70b_master_traces import EpisodeState, run_wave
    c = copy.deepcopy(mini_cfg)
    c["decoding"]["question_constraint"] = "none"
    c["decoding"]["final_constraint"] = "none"
    c["engine"]["constraint_engine"] = "none"                       # the documented fallback configuration
    states = [EpisodeState(i, raw_train[i], "train", c) for i in range(2)]
    recs = run_wave(mock_teacher(policy="first", final="first", malformed_every=3), prompts, c, bank, states, 0)
    n_bad = 0
    for r in recs:
        assert len(r["turns"]) == 10 == len(r["interactions"]) and r["decoding"]["question_constraint"] == "none"
        assert r["teacher_config"]["constraint"] == "none"
        bad = [t for t in r["turns"] if not t["valid"]]
        n_bad += len(bad)
        assert r["n_invalid_questions"] == len(bad) == sum(1 for v in r["valid_by_query"] if not v)
        for t in bad:
            assert t["answer"] is None and t["feedback"] == "Invalid question." and not t["in_legal_set"] and t["i"] is None
        assert sum(1 for i, j, a in r["interactions"] if i is None) == len(bad)
        assert r["rates"]["valid_question_rate"] == pytest.approx(1 - len(bad) / 10)
        assert len(r["diagnostics"]["ref_eig_optimal_by_query"]) == 10 if "diagnostics" in r else True
        if not r["final_parse_success"]:
            assert r["teacher_recommendation_idx"] is None and not r["success_at_10"] and r["norm_regret_at_10"] == 1.0
    assert n_bad > 0 and any(not r["final_parse_success"] for r in recs)


def test_parts_resume_and_merge(tmp_path, mini_cfg, bank, prompts, raw_train):
    from generate_70b_master_traces import EpisodeState, merge_parts, part_complete, part_path, run_wave
    from master_trace_schema import read_jsonl, write_jsonl_atomic
    pdir = str(tmp_path)
    mock = mock_teacher(policy="first", final="first")
    for start, end in [(0, 2), (2, 3)]:
        recs = run_wave(mock, prompts, mini_cfg, bank, [EpisodeState(i, raw_train[i], "train", mini_cfg) for i in range(start, end)], 0)
        write_jsonl_atomic(part_path(pdir, start, end), recs)
    ph = prompts["template_sha256"]
    assert part_complete(part_path(pdir, 0, 2), 2, mini_cfg, bank, ph)
    assert not part_complete(part_path(pdir, 3, 5), 2, mini_cfg, bank, ph)          # absent
    assert not part_complete(part_path(pdir, 2, 3), 2, mini_cfg, bank, ph)          # wrong expected count
    out = os.path.join(pdir, "merged.jsonl")
    assert merge_parts(pdir, [(0, 2), (2, 3)], out, 3, diag={"n_particles": TEST_PARTICLES, "seed": 0, "tau": 0.1}, workers=1) == 3
    merged = read_jsonl(out)
    assert [r["row_idx"] for r in merged] == [0, 1, 2] and all("diagnostics" in r for r in merged)
    other = copy.deepcopy(mini_cfg)
    other["teacher_revision"] = "deadbeef"
    with pytest.raises(RuntimeError, match="different teacher condition"):
        part_complete(part_path(pdir, 0, 2), 2, other, bank, ph)


def test_mock_teacher_reads_only_the_transcript(mini_cfg, prompts, raw_train):
    from generate_70b_master_traces import EpisodeState, question_requests
    from teacher_backends import MockTeacher
    s = EpisodeState(0, raw_train[0], "train", mini_cfg)
    req = question_requests(prompts, [s], mini_cfg["decoding"])[0]
    seen_t, seen_s, unseen_t, unseen_s, hist, is_final = MockTeacher.public_state(req["messages"])
    assert seen_t == s.seen and unseen_t == s.unseen and hist == [] and not is_final
    assert np.allclose(seen_s, raw_train[0]["seen_movies_attribute_scores"])
    assert np.allclose(unseen_s, raw_train[0]["unseen_movies_attribute_scores"])


def test_cli_full_mock_run_resume_qc_and_report(tmp_path, mini_cfg):
    """The real CLIs on the miniature bank: generate (mock, resumable) -> QC -> report."""
    import generate_70b_master_traces as G
    import report_70b_teacher as R
    import validate_70b_master_traces as V
    from common import sha256_file, trace_file
    cfg_path = dump_cfg(mini_cfg, tmp_path / "cfg.yaml")
    common = ["--config", cfg_path, "--backend", "mock", "--mode", "full", "--wave-size", "2", "--resume", "--diag-workers", "1"]
    for split in ("train", "val", "synthetic_test"):
        assert G.main(common + ["--split", split]) == 0
        assert os.path.exists(trace_file(mini_cfg, split))
    h = sha256_file(trace_file(mini_cfg, "train"))
    assert G.main(common + ["--split", "train"]) == 0 and sha256_file(trace_file(mini_cfg, "train")) == h   # resume = no-op
    out = tmp_path / "qc.json"
    assert V.main(["--config", cfg_path, "--out", str(out)]) == 0
    res = json.load(open(out))
    assert res["status"] == "PASS" and res["n_failed"] == 0
    doc = tmp_path / "report.md"
    assert R.main(["--config", cfg_path, "--doc", str(doc)]) == 0 and os.path.exists(doc)
    rep = json.load(open(os.path.join(mini_cfg["traces_dir"], "reports", "master_trace_70b_report.json")))
    assert set(rep["by_split"]) == {"train", "val", "synthetic_test"}
    assert "elbo_eig" in rep["reference"]["train"] and "error" not in rep["reference"]["train"]["elbo_eig"]
    assert rep["by_split"]["train"]["valid_question_rate"]["mean"] == 1.0


def test_cli_smoke_mock_on_a_bank_without_reference_traces(tmp_path, mini_cfg):
    """The smoke run rolls the debug bank; its QC must not pair episode IDs against the main bank's Bayesian reference traces
    (T70 523819 failed exactly there: 10 smoke rows vs 3600 reference rows).  The full run keeps the hard pairing check."""
    import shutil
    import generate_70b_master_traces as G
    dbg = tmp_path / "bank_debug2"
    dbg.mkdir()
    for f in ("bank_manifest.json", "title_vocabulary.json"):
        shutil.copy(os.path.join(mini_cfg["bank"], f), dbg / f)
    m = json.load(open(dbg / "bank_manifest.json"))
    for split, n in (("train", 2), ("val", 1), ("synthetic_test", 1)):          # a different, smaller bank than the reference
        rows = [l for l in open(os.path.join(mini_cfg["bank"], f"{split}.jsonl")) if l.strip()][:n]
        (dbg / f"{split}.jsonl").write_text("".join(rows))
        m["splits"][split]["rows"] = n
    json.dump(m, open(dbg / "bank_manifest.json", "w"))
    c = copy.deepcopy(mini_cfg)
    c["debug_bank"], c["traces_dir"] = str(dbg), str(tmp_path / "traces")
    c["smoke"] = dict(c["smoke"], bank="debug", splits=["train", "val", "synthetic_test"], wave_size=2, bench_rows=0,
                      report=str(tmp_path / "smoke.md"))
    cfg_path = dump_cfg(c, tmp_path / "cfg.yaml")
    assert G.main(["--config", cfg_path, "--backend", "mock", "--mode", "smoke", "--diag-workers", "1"]) == 0
    rep = json.load(open(os.path.join(c["traces_dir"], "smoke", "smoke_report.json")))
    assert rep["status"] == "PASS" and rep["checks"]["qc_pass"] and rep["n_smoke_episodes"] == 4
    qc = json.load(open(os.path.join(c["traces_dir"], "smoke", "smoke_qc.json")))
    assert qc["n_failed"] == 0 and sum("reference pairing" in k for k in qc["checks"]) == 3
    # the full-run QC on the same smoke traces WITH the pairing check must fail (different episodes than the reference)
    import validate_70b_master_traces as V
    from common import load_config
    res = V.validate_all(load_config(cfg_path), traces_dir=os.path.join(c["traces_dir"], "smoke"), bank_dir=str(dbg),
                         splits=["train"], expected_bank_hash=None, allow_missing_reference=True, allow_missing_diagnostics=False,
                         diag_particles=TEST_PARTICLES)
    assert res["status"] == "FAIL" and any("episode IDs == reference" in f for f in res["failures"])
