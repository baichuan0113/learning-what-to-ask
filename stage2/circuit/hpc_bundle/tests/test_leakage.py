from circuit_generator import INVENTORIES, generate_episode
from official_test_manifest import exclusion_set_hash
from validate_episode import get_hypothesis_pool, validate_episode


def test_manifest_frozen_and_hashed(official_manifest):
    m = official_manifest
    assert m["num_rows"] == 300
    assert m["unique_theta_count"] == 300 == len(set(m["theta_stars"]))
    assert m["manifest_sha256"] == exclusion_set_hash(m["theta_stars"])
    assert len(m["theta_star_hashes"]) == 300
    assert m["inventory_counts"] == {"1/5/2": 100, "3/3/0": 100, "3/3/1": 100}
    for t in m["theta_stars"]:
        assert len(t) == 24 and set(t) <= {"0", "1"}


def test_no_official_test_overlap(official_theta):
    for inv in INVENTORIES:
        pool = get_hypothesis_pool({"AND": inv[0], "OR": inv[1], "NOT": inv[2]})
        accepted = 0
        for seed in range(150):
            ep = generate_episode(inv, seed)
            v = validate_episode(ep, official_theta, pool)
            assert not v["hard_failure"], v
            if v["accepted"]:
                accepted += 1
                assert ep["theta_star"] not in official_theta
            else:
                assert v["reason"] == "official_test_overlap"
        assert accepted > 0


def test_validator_rejects_injected_official_theta(official_manifest, official_theta):
    row = official_manifest["rows"][0]
    ep = generate_episode((row["components"]["AND"], row["components"]["OR"], row["components"]["NOT"]), 0)
    ep["circuits_hidden"] = list(row["circuits"])           # smuggle an official task in
    ep["theta_star"] = row["theta_star"]
    from circuit_evaluator import evaluate_truth_tables
    ep["truth_tables_hidden"] = evaluate_truth_tables(row["circuits"])
    v = validate_episode(ep, official_theta)
    assert not v["accepted"] and v["reason"] == "official_test_overlap" and not v["hard_failure"]


def test_validator_flags_hard_failures(official_theta):
    ep = generate_episode((3, 3, 0), 3)
    bad = dict(ep, theta_star="0" * 24)                       # stored table does not match
    v = validate_episode(bad, official_theta)
    assert not v["accepted"] and v["hard_failure"] and v["reason"] == "stored_tables_match"
    bad = dict(ep, circuits_hidden=[ep["circuits_hidden"][0]] * 3)   # wrong gate counts
    v = validate_episode(bad, official_theta)
    assert not v["accepted"] and v["hard_failure"] and v["reason"] == "gate_inventory"
    bad = dict(ep, components={"AND": 2, "OR": 4, "NOT": 0})
    v = validate_episode(bad, official_theta)
    assert v["reason"] == "inventory_allowed" and v["hard_failure"]
