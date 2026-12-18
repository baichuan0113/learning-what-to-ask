import json
import os

import numpy as np

from movie_generator import DEFAULT_PARAMS, generate_bank, build_title_vocabulary
from movie_task import (ATTRIBUTES, MIN_CREDIT, episode_from_row, table_hash, theta_key, utilities, load_official_manifest)
from validate_episode import validate_bank, validate_episode

from conftest import DEBUG_BANK


def _bank(exclusions, seed=7, n_sets=3, users=2, split=(1, 1, 1)):
    return generate_bank("t", n_sets, users, split, seed, 120, exclusions)


def test_generator_deterministic(exclusions):
    a = _bank(exclusions)
    b = _bank(exclusions)
    assert json.dumps(a["splits"]) == json.dumps(b["splits"])
    c = _bank(exclusions, seed=8)
    assert json.dumps(a["splits"]) != json.dumps(c["splits"])


def test_episodes_valid_and_calibrated(exclusions):
    eps = [e for eps in _bank(exclusions, n_sets=6, users=3, split=(4, 1, 1))["splits"].values() for e in eps]
    assert all(validate_episode(e, exclusions) == [] for e in eps)
    seen = np.array([mv for e in eps for mv in e["seen_movies_attribute_scores"]])
    unseen = np.array([mv for e in eps for mv in e["unseen_movies_attribute_scores"]])
    assert seen.min() >= MIN_CREDIT and unseen.min() >= MIN_CREDIT
    assert set(np.isclose(seen, MIN_CREDIT).sum(1).tolist()) <= {3, 4, 5}
    assert all(abs(v * 10 - round(v * 10)) < 1e-6 for v in seen.ravel())
    assert all(abs(v * 100 - round(v * 100)) < 1e-6 for v in unseen.ravel())
    assert all(e["movie_attributes"] == ATTRIBUTES for e in eps)
    keys = [e["theta_key"] for e in eps]
    assert len(set(keys)) == len(keys)


def test_validator_catches_violations(exclusions):
    e = _bank(exclusions)["splits"]["train"][0]
    good = json.loads(json.dumps(e))
    assert validate_episode(good, exclusions) == []
    bad = json.loads(json.dumps(e)); bad["seen_movies_names"][0] = next(iter(exclusions["titles"]))
    assert any("official title" in v for v in validate_episode(bad, exclusions))
    bad = json.loads(json.dumps(e)); bad["theta_star"][0] = 0.25; bad["user_preference_function"][0] = 0.25
    assert any("grid" in v or "theta" in v for v in validate_episode(bad, exclusions))
    bad = json.loads(json.dumps(e)); bad["unseen_movies_attribute_scores"][0][0] = 1.234
    assert any("2-decimal" in v for v in validate_episode(bad, exclusions))
    bad = json.loads(json.dumps(e)); bad["seen_movies_names"][1] = bad["seen_movies_names"][0]
    assert any("duplicate" in v for v in validate_episode(bad, exclusions))
    bad = json.loads(json.dumps(e)); bad["u_unseen"][0] += 1.0
    assert any("utilities" in v for v in validate_episode(bad, exclusions))
    off = json.loads(json.dumps(e))
    exc2 = dict(exclusions); exc2["theta_keys"] = set(exclusions["theta_keys"]) | {off["theta_key"]}
    assert any("official theta" in v for v in validate_episode(off, exc2))


def test_exclusions_enforced_in_generation(exclusions):
    first = _bank(exclusions, seed=3)["splits"]["train"][0]
    exc_theta = dict(exclusions); exc_theta["theta_keys"] = set(exclusions["theta_keys"]) | {first["theta_key"]}
    b = _bank(exc_theta, seed=3)
    assert all(e["theta_key"] != first["theta_key"] for eps in b["splits"].values() for e in eps)
    assert b["config"]["rejected"]["theta"] >= 1
    exc_table = dict(exclusions); exc_table["table_hashes"] = set(exclusions["table_hashes"]) | {first["table_hash"]}
    b = _bank(exc_table, seed=3)
    assert all(e["table_hash"] != first["table_hash"] for eps in b["splits"].values() for e in eps)
    assert b["config"]["rejected"]["table"] >= 1


def test_debug_bank_split_disjoint(exclusions):
    res = validate_bank(DEBUG_BANK, exclusions)
    assert res["status"] == "PASS", res["failures"]
    sets = {}
    for s in ("train", "val", "synthetic_test"):
        with open(os.path.join(DEBUG_BANK, f"{s}.jsonl")) as f:
            sets[s] = {json.loads(l)["set_id"] for l in f if l.strip()}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["synthetic_test"])


def test_titles_not_official(exclusions):
    rng = np.random.default_rng(0)
    vocab = build_title_vocabulary(rng, 300, sorted(exclusions["titles"]))
    assert len(set(vocab)) == 300 and not (set(vocab) & exclusions["titles"])


def test_episode_from_row_matches_stage1_loader(official_manifest):
    import torch
    import mtp_validation as mv
    row = official_manifest["rows"][0]
    ep = episode_from_row(row, 0)
    s1 = mv.load_all_episodes(limit=1)[0]
    for k in ("theta_eff", "col_std", "seen", "unseen", "u_true_unseen", "u_true_seen"):
        assert torch.equal(ep[k], s1[k]), k
    u = utilities(row["user_preference_function"], row["unseen_movies_attribute_scores"])
    assert np.allclose(u, ep["u_unseen"]) and np.allclose(u, s1["u_true_unseen"].numpy(), atol=1e-5)
    assert theta_key(row["user_preference_function"]) == ",".join(f"{v:.1f}" for v in row["user_preference_function"])
    assert table_hash(row["seen_movies_attribute_scores"], row["unseen_movies_attribute_scores"]) == \
        table_hash(row["seen_movies_attribute_scores"][::-1], row["unseen_movies_attribute_scores"][::-1])
