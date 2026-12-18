import json
import os

from evaluation.tests.helpers import BUNDLE


def test_official_manifest_has_300_rows(cfg, episodes):
    from interactive_environment import EXPECTED_ROWS, sha256_file
    path = os.path.join(BUNDLE, cfg["official_manifest"])
    m = json.load(open(path))
    assert m["num_rows"] == len(m["rows"]) == EXPECTED_ROWS == 300
    assert len(episodes) == 300 and [e["row_idx"] for e in episodes] == list(range(300))
    assert sha256_file(path) == cfg["expected_manifest_file_sha256"]


def test_inventories_and_ground_truth_in_pool(episodes):
    from interactive_environment import hypothesis_space, inventory_label
    labels = {inventory_label(e["inventory"]) for e in episodes}
    assert labels == {"3/3/0", "3/3/1", "1/5/2"}
    for e in episodes[:: 25]:
        lookups, pred = hypothesis_space(e["inventory"])
        assert "".join(str(int(b)) for b in e["theta_star"]) == lookups[e["theta_star_idx"]]


def test_wrong_row_count_stops(tmp_path, cfg):
    import pytest
    from interactive_environment import load_official_episodes
    m = json.load(open(os.path.join(BUNDLE, cfg["official_manifest"])))
    m["rows"] = m["rows"][:299]
    m["num_rows"] = 299
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(m))
    with pytest.raises(RuntimeError, match="STOP"):
        load_official_episodes(str(p))
    load_official_episodes(os.path.join(BUNDLE, cfg["official_manifest"]))   # restore the cached rows


def test_same_prompt_hash_for_both_models(cfg, prompts):
    from interactive_environment import build_query_messages
    assert prompts["template_sha256"] == cfg["expected_prompt_template_sha256"]
    comp = {"AND": 3, "OR": 3, "NOT": 1}
    # message construction has no condition argument: both models get byte-identical prompts
    a = build_query_messages(prompts["prompts"], comp, [("<query>A(0,0,0)</query>", "1")])
    b = build_query_messages(prompts["prompts"], comp, [("<query>A(0,0,0)</query>", "1")])
    assert a == b and a[0]["content"] == prompts["prompts"]["instruction"]


def test_query_budget_is_18(cfg):
    from interactive_environment import PROTOCOL, QUERY_BUDGET
    assert QUERY_BUDGET == cfg["query_budget"] == PROTOCOL["query_budget"] == 18


def test_config_is_greedy_single_shared_decoding(cfg):
    d = cfg["decoding"]
    assert d["do_sample"] is False and d["num_beams"] == 1 and d["batch_size"] == 1
    assert d["query_max_new_tokens"] == 32 and d["final_max_new_tokens"] == 64
    assert cfg["conditions"] == ["base", "elbo_eig_student"]
    assert cfg["bootstrap"]["samples"] == 10000 and cfg["bootstrap"]["seed"] == 0
