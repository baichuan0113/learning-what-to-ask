import random

import pytest

from circuit_generator import (ALLOCATION_MODES, INVENTORIES, PRIVATE_FIELDS, allocate_gates,
                               generate_episode, public_view)
from validate_episode import circuit_structure, get_hypothesis_pool


def test_generator_deterministic_by_seed():
    for inv in INVENTORIES:
        for seed in (0, 1, 12345):
            a = generate_episode(inv, seed)
            b = generate_episode(inv, seed)
            assert a == b
        assert generate_episode(inv, 1) != generate_episode(inv, 2)


@pytest.mark.parametrize("mode", ALLOCATION_MODES)
def test_gate_inventory_exact(mode):
    for inv in INVENTORIES:
        for seed in range(200):
            ep = generate_episode(inv, seed, allocation=mode)
            circuits = ep["circuits_hidden"]
            got = (sum(c.count("&") for c in circuits), sum(c.count("|") for c in circuits),
                   sum(c.count("not") for c in circuits))
            assert got == inv
            assert ep["components"] == {"AND": inv[0], "OR": inv[1], "NOT": inv[2]}


def test_only_intended_inventories():
    with pytest.raises(ValueError):
        generate_episode((2, 4, 0), 0)
    with pytest.raises(ValueError):
        generate_episode((3, 3, 2), 0)


def test_each_input_used_once_and_two_binary_gates():
    for inv in INVENTORIES:
        for seed in range(100):
            for c in generate_episode(inv, seed)["circuits_hidden"]:
                s = circuit_structure(c)
                assert s["ok"], s["problems"]
                assert s["var_counts"] == [1, 1, 1]
                assert s["n_and"] + s["n_or"] == 2


def test_paper_allocation_constraint():
    rng = random.Random(0)
    for inv in INVENTORIES:
        for _ in range(200):
            alloc = allocate_gates(rng, inv, "paper")
            assert all(a + o == 2 for a, o, n in alloc)
            assert tuple(sum(t[i] for t in alloc) for i in range(3)) == inv


@pytest.mark.parametrize("mode", ALLOCATION_MODES)
def test_theta_in_hypothesis_pool(mode):
    for inv in INVENTORIES:
        pool = get_hypothesis_pool({"AND": inv[0], "OR": inv[1], "NOT": inv[2]})
        for seed in range(300):
            assert generate_episode(inv, seed, allocation=mode)["theta_star"] in pool


def test_string_format_matches_dataset(official_manifest):
    # every generated circuit must be parseable by the same structural grammar as the
    # official circuits, and the official circuits must pass the same structural checks
    for row in official_manifest["rows"]:
        for c in row["circuits"]:
            assert circuit_structure(c)["ok"]
    for inv in INVENTORIES:
        for seed in range(50):
            for c in generate_episode(inv, seed)["circuits_hidden"]:
                assert c.startswith("( ") and c.endswith(" )")
                assert circuit_structure(c)["ok"]


def test_hidden_fields_are_marked_private():
    ep = generate_episode((3, 3, 1), 7)
    assert set(PRIVATE_FIELDS) <= set(ep["private_fields"])
    pub = public_view(ep)
    for k in PRIVATE_FIELDS:
        assert k not in pub
    assert "theta_star" not in pub and "circuits_hidden" not in pub
    assert {"num_circuits", "num_inputs", "components", "episode_id"} <= set(pub)
