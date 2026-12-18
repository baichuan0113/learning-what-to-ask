import pytest

from circuit_generator import INVENTORIES, generate_episode
from generate_episode_bank import generate_bank
from split_episode_bank import check_split_disjoint, split_by_theta
from validate_episode import get_hypothesis_pool


def test_split_disjoint_by_theta():
    # repeated theta* under different seeds must land in one split
    episodes = [generate_episode((3, 3, 0), s) for s in range(400)]
    splits, assignment = split_by_theta(episodes, 0.8, 0.1, 0.1, seed=0)
    overlaps = check_split_disjoint(splits)
    assert all(v == 0 for v in overlaps.values())
    assert sum(len(v) for v in splits.values()) == len(episodes)
    for name, eps in splits.items():
        for e in eps:
            assert assignment[e["theta_star"]] == name
    assert len({e["theta_star"] for e in episodes}) < len(episodes)   # duplicates were present
    for name in ("train", "val", "synthetic_test"):
        assert len(splits[name]) > 0
    # deterministic in the split seed
    splits2, assignment2 = split_by_theta(episodes, 0.8, 0.1, 0.1, seed=0)
    assert assignment2 == assignment
    with pytest.raises(RuntimeError):
        check_split_disjoint({"a": episodes[:10], "b": episodes[:10]})


def test_smoke_100_episodes(official_theta):
    weights = {inv: 1.0 for inv in INVENTORIES}
    episodes, stats, validations = generate_bank(100, weights, seed=99, unique_theta=True,
                                                 official_theta=official_theta, verbose=False)
    assert len(episodes) == 100
    assert stats["hard_failures"] == 0
    assert all(v["checks"].get("hypothesis_pool_membership", True) for v in validations)
    assert all(e["theta_star"] not in official_theta for e in episodes)
    assert len({e["theta_star"] for e in episodes}) == 100
    for inv in INVENTORIES:
        pool = get_hypothesis_pool({"AND": inv[0], "OR": inv[1], "NOT": inv[2]})
        for e in episodes:
            if (e["components"]["AND"], e["components"]["OR"], e["components"]["NOT"]) == inv:
                assert e["theta_star"] in pool
    splits, _ = split_by_theta(episodes, seed=0)
    assert all(v == 0 for v in check_split_disjoint(splits).values())
