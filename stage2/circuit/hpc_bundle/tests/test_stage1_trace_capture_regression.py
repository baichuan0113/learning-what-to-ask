"""Plan 11.3 / 40: the MAP-capture extension must not change Stage-1 behaviour."""
import json
import os

import numpy as np
import pytest
import torch

from bank_adapter import load_bank_split
from circuit_validation import BENCH_TURNS, TURNS, compute_metrics, compute_snapshot, run_episode

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
GOLDEN = os.path.join(HERE, "golden", "stage1_golden.json")


@pytest.fixture(scope="module")
def golden():
    with open(GOLDEN) as f:
        return json.load(f)


def _episode(case):
    bank = os.path.join(BUNDLE, "data", "circuit_decoding", case["bank"])
    ep = load_bank_split(bank, case["split"])[case["row_idx"]]
    assert ep["key"] == case["episode_id"]
    return ep


def _assert_traj_equal(a, b, keys):
    for k in keys:
        assert k in b, k
        x, y = np.asarray(a[k], dtype=float), np.asarray(b[k], dtype=float)
        assert x.shape == y.shape, k
        np.testing.assert_array_equal(x, y, err_msg=k)


def test_capture_maps_does_not_change_old_run_episode_outputs(golden):
    torch.set_num_threads(1)
    for case in golden["cases"]:
        ep = _episode(case)
        old = case["traj"]
        keys = list(old.keys())
        new_default = run_episode(ep, case["model"], seed=case["seed"])            # capture_maps=False
        assert set(new_default.keys()) == set(keys), "default output keys changed"
        _assert_traj_equal(old, new_default, keys)
        new_cap = run_episode(ep, case["model"], seed=case["seed"], capture_maps=True)
        assert set(new_cap.keys()) == set(keys) | {"map_idx", "map_table"}
        _assert_traj_equal(old, new_cap, keys)


def test_map_table_length_is_turns_plus_one(golden):
    torch.set_num_threads(1)
    for case in golden["cases"][:6]:
        ep = _episode(case)
        traj = run_episode(ep, case["model"], seed=case["seed"], capture_maps=True)
        assert len(traj["map_table"]) == TURNS + 1 == len(traj["map_idx"])
        assert len(traj["interactions"]) == TURNS
        for t in traj["map_table"]:
            assert len(t) == 24 and set(t) <= {"0", "1"}


def test_map_at_18_matches_success_at_18(golden):
    torch.set_num_threads(1)
    truth_of = {}
    for case in golden["cases"]:
        ep = _episode(case)
        truth = "".join(str(int(b)) for b in ep["theta_star"])
        traj = run_episode(ep, case["model"], seed=case["seed"], capture_maps=True)
        for t in range(TURNS + 1):
            assert (traj["map_table"][t] == truth) == bool(traj["success"][t])
            acc = np.mean([a == b for a, b in zip(traj["map_table"][t], truth)])
            assert abs(acc - traj["bit_acc"][t]) < 1e-12
        assert (traj["map_table"][BENCH_TURNS] == truth) == bool(traj["success"][BENCH_TURNS])


def test_compute_metrics_is_same_draw_as_compute_snapshot():
    rng = np.random.RandomState(0)
    pred = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=np.uint8)
    ep = {"theta_star": pred[1], "theta_star_idx": 1}
    probs = np.array([0.5, 0.5, 0.0])
    exact = np.array([0.5, 0.5, 0.0])
    m1 = compute_metrics(probs, ep, pred, exact, np.random.RandomState(7))
    m2, idx, table = compute_snapshot(probs, ep, pred, exact, np.random.RandomState(7))
    assert m1 == m2
    assert table == "".join(str(b) for b in pred[idx])
    assert (table == "101") == bool(m2["success"])
