"""Plan section 37 tests: episode pairing, teacher-visible information, structured decoding,
environment correctness, Master Trace shape (CPU, mock teacher)."""
import json
import os

import numpy as np
import pytest

from teacher_70b.tests.conftest import BUNDLE  # noqa: F401


def test_70b_uses_episode_bank_main(cfg, bank):
    assert cfg["bank"].rstrip("/").endswith("episode_bank_main")
    assert bank["bank_name"] == "main" and bank["bank_dirname"] == "episode_bank_main"
    assert bank["bank_manifest_hash"] == cfg["expected_bank_manifest_sha256"]
    assert "poolweighted" not in cfg["bank"]


def test_70b_episode_ids_match_elbo_eig(cfg, raw_train):
    from common import reference_trace_file, resolve
    from master_trace_schema import load_raw_bank_split, read_jsonl
    for split in cfg["splits"]:
        raw = load_raw_bank_split(resolve(cfg["bank"]), split)
        ref = read_jsonl(reference_trace_file(cfg, split))
        assert [r["episode_id"] for r in raw] == [r["episode_id"] for r in ref]
        assert [r["theta_star"] for r in raw] == [r["theta_star"] for r in ref]
        assert all(r["split"] == split for r in ref)
    assert len(raw_train) == 3397


def test_70b_prompt_has_no_hidden_theta(cfg, bank, pinfo, raw_train):
    from generate_70b_master_traces import EpisodeState, final_requests, query_requests
    from teacher_backends import MockTeacher
    from sft_format import visible_text
    s = EpisodeState(0, raw_train[0], "train")
    theta = raw_train[0]["theta_star"]
    for t in range(18):
        req = query_requests(pinfo["prompts"], [s], cfg["decoding"])[0]
        text = "\n".join(m["content"] for m in req["messages"])
        assert theta not in text and all(c not in text for c in raw_train[0]["circuits_hidden"])
        for v in raw_train[0]["truth_tables_hidden"].values():
            assert v not in text.replace("000000000000000000000000", "")
        out = MockTeacher(policy="first").generate([req])[0]
        from generate_70b_master_traces import apply_query_output
        apply_query_output(s, t + 1, out, 1.0)
    req = final_requests(pinfo["prompts"], [s], cfg["decoding"])[0]
    text = "\n".join(m["content"] for m in req["messages"])
    assert theta not in text
    assert set(m["role"] for m in req["messages"]) == {"system", "user", "assistant"}


def test_70b_prompt_has_no_eig_or_posterior(cfg, bank, pinfo, raw_train):
    from generate_70b_master_traces import EpisodeState, apply_query_output, final_requests, query_requests
    from teacher_backends import MockTeacher
    s = EpisodeState(1, raw_train[1], "train")
    mock = MockTeacher(policy="eig")
    seen = []
    for t in range(18):
        req = query_requests(pinfo["prompts"], [s], cfg["decoding"])[0]
        seen.append("\n".join(m["content"] for m in req["messages"]))
        apply_query_output(s, t + 1, mock.generate([req])[0], 1.0)
    seen.append("\n".join(m["content"] for m in final_requests(pinfo["prompts"], [s], cfg["decoding"])[0]["messages"]))
    for text in seen:
        for kw in ("EIG", "posterior", "entropy", "regret", "version space", "ELBO", "Bayes", "hypothes"):
            assert kw.lower() not in text.lower(), kw
    # the constraint object carries only the public legal-action list
    req = query_requests(pinfo["prompts"], [s], cfg["decoding"])[0]
    assert req["constraint"] is None or set(req["constraint"]) == {"choice"}


def test_structured_query_is_legal():
    from structured_decoding import ALL_QUERY_STRINGS, constraint_for_query, legal_query_choices, query_is_legal
    from sft_format import parse_query
    assert len(ALL_QUERY_STRINGS) == 24 and all(parse_query(q) == a for a, q in enumerate(ALL_QUERY_STRINGS))
    con = constraint_for_query("choice", {3: 1, 7: 0})
    assert set(con) == {"choice"} and len(con["choice"]) == 22
    assert all(query_is_legal(q, {3: 1, 7: 0}) for q in con["choice"])
    assert not query_is_legal("<query>A(0,1,1)</query>", {3: 1}) and not query_is_legal("A(0,1,1)", {})
    assert constraint_for_query("none", {}) is None
    with pytest.raises(ValueError):
        constraint_for_query("json", {})


def test_structured_query_does_not_repeat(cfg, bank, pinfo, raw_train, mock_records):
    from structured_decoding import legal_query_choices
    for r in mock_records:
        acts = [t["action_id"] for t in r["turns"]]
        assert len(acts) == 18 and len(set(acts)) == 18 and all(t["valid"] and not t["repeated"] for t in r["turns"])
    assert legal_query_choices({a: 0 for a in range(23)}) == ["<query>C(1,1,1)</query>"]
    with pytest.raises(RuntimeError):
        from structured_decoding import constraint_for_query
        constraint_for_query("choice", {a: 0 for a in range(24)})


def test_environment_answer_matches_theta(mock_records):
    for r in mock_records:
        theta = r["theta_star"]
        for t in r["turns"]:
            assert t["environment_answer"] == int(theta[t["action_id"]]) and t["feedback"] == str(t["environment_answer"])
        assert all(y == int(theta[a]) for a, y in r["interactions"])


def test_final_guess_is_24_bits(mock_records):
    from structured_decoding import GUESS_REGEX, constraint_for_final
    import re
    assert constraint_for_final("regex") == {"regex": GUESS_REGEX}
    for r in mock_records:
        assert re.fullmatch(GUESS_REGEX, r["raw_final_output"]) and r["final_parse_success"]
        assert len(r["teacher_final_guess_at_18"]) == 24 and set(r["teacher_final_guess_at_18"]) <= {"0", "1"}
        assert r["success_at_18"] == (r["teacher_final_guess_at_18"] == r["theta_star"])


def test_master_trace_has_18_queries(mock_records, cfg, bank, pinfo):
    from common import SCHEMA_VERSION
    for r in mock_records:
        assert r["schema_version"] == SCHEMA_VERSION and r["query_budget"] == 18
        assert len(r["turns"]) == 18 and len(r["interactions"]) == 18 and len(r["action_names"]) == 18
        assert r["teacher_model"] == cfg["teacher_model"] and r["teacher_revision"] == cfg["teacher_revision"]
        assert r["teacher_seed"] == 0 and r["bank_manifest_hash"] == bank["bank_manifest_hash"]
        assert r["prompt_template_sha256"] == pinfo["template_sha256"]
        for k in ("generation_latency_ms", "exact_selected_eig", "exact_max_eig", "eig_regret", "eig_optimal", "raw_teacher_output", "parsed_query"):
            assert all(k in t for t in r["turns"])
        assert r["raw_outputs_canonical"] and r["n_invalid_queries"] == 0 and r["n_repeated_queries"] == 0
    # the exact-EIG mock is EIG-optimal at every turn, so the post-hoc diagnostics must say so
    assert all(t["eig_optimal"] and t["eig_regret"] < 1e-9 for r in mock_records for t in r["turns"])
    assert all(r["success_at_18"] == r["identified_at_18"] for r in mock_records)


def test_fallback_mode_records_invalid_and_repeats(cfg, bank, pinfo, raw_train):
    """Unconstrained decoding must go through the frozen invalid/repeat policy (no free retries)."""
    import copy
    from generate_70b_master_traces import EpisodeState, run_wave
    from teacher_backends import MockTeacher
    c = copy.deepcopy(cfg)
    c["decoding"]["query_constraint"] = "none"
    c["decoding"]["final_constraint"] = "none"
    states = [EpisodeState(i, raw_train[i], "train") for i in range(2)]
    recs = run_wave(MockTeacher(policy="first", final="zeros", malformed_every=5), pinfo["prompts"], pinfo, c, bank, states, 0)
    for r in recs:
        assert len(r["turns"]) == 18 and r["n_invalid_queries"] > 0
        bad = [t for t in r["turns"] if not t["valid"]]
        assert all(t["environment_answer"] is None and t["feedback"] == "Invalid query." and t["eig_regret"] > 0 for t in bad)
        assert len(r["interactions"]) == 18 - r["n_invalid_queries"] - r["n_repeated_queries"]


def test_parts_resume_and_merge(tmp_path, cfg, bank, pinfo, raw_train):
    import copy
    from generate_70b_master_traces import merge_parts, part_complete, part_path, run_wave
    from generate_70b_master_traces import EpisodeState
    from teacher_backends import MockTeacher
    from master_trace_schema import read_jsonl, write_jsonl_atomic
    pdir = str(tmp_path)
    mock = MockTeacher(policy="first")
    for start, end in [(0, 2), (2, 4)]:
        recs = run_wave(mock, pinfo["prompts"], pinfo, cfg, bank, [EpisodeState(i, raw_train[i], "train") for i in range(start, end)], 0)
        write_jsonl_atomic(part_path(pdir, start, end), recs)
    ph = pinfo["template_sha256"]
    assert part_complete(part_path(pdir, 0, 2), 2, cfg, bank, ph) and not part_complete(part_path(pdir, 4, 6), 2, cfg, bank, ph)
    out = os.path.join(pdir, "merged.jsonl")
    assert merge_parts(pdir, [(0, 2), (2, 4)], out, 4) == 4
    assert [r["row_idx"] for r in read_jsonl(out)] == [0, 1, 2, 3]
    other = copy.deepcopy(cfg)
    other["teacher_revision"] = "deadbeef"
    with pytest.raises(RuntimeError, match="different teacher condition"):
        part_complete(part_path(pdir, 0, 2), 2, other, bank, ph)


def test_mock_teacher_sees_public_information_only(pinfo, raw_train):
    from generate_70b_master_traces import EpisodeState, query_requests
    from teacher_backends import MockTeacher
    s = EpisodeState(0, raw_train[0], "train")
    req = query_requests(pinfo["prompts"], [s], {"query_constraint": "choice", "query_max_tokens": 24})[0]
    inv, hist = MockTeacher._public_state(req["messages"])
    assert inv == tuple(s.inventory) and hist == []
