import numpy as np


def test_eig_tie_handling():
    from exact_eig_diagnostics import EIGTracker
    # 4 hypotheses; action 0 and 1 both split 2/2 (1 bit), action 2 splits 3/1, action 3 is useless
    pred = np.zeros((4, 24), dtype=np.uint8)
    pred[:, 0] = [0, 0, 1, 1]
    pred[:, 1] = [0, 1, 0, 1]
    pred[:, 2] = [0, 0, 0, 1]
    tr = EIGTracker(pred)
    s0 = tr.score_turn(0, True, False)
    s1 = tr.score_turn(1, True, False)
    s2 = tr.score_turn(2, True, False)
    assert s0["eig_optimal"] and s1["eig_optimal"] and not s2["eig_optimal"]
    assert s0["exact_max_eig"] == s1["exact_max_eig"] == 1.0
    assert sorted(s0["tied_optimal_actions"]) == [0, 1] and s0["n_tied_optimal_actions"] == 2
    assert abs(s2["eig_regret"] - (1.0 - s2["exact_selected_eig"])) < 1e-12 and 0 < s2["exact_selected_eig"] < 1


def test_wasted_turn_semantics():
    from exact_eig_diagnostics import EIGTracker
    pred = np.zeros((4, 24), dtype=np.uint8)
    pred[:, 0] = [0, 0, 1, 1]
    tr = EIGTracker(pred)
    inv = tr.score_turn(None, False, False)
    assert inv["exact_selected_eig"] == 0.0 and inv["eig_regret"] == 1.0 and inv["eig_optimal"] is False
    tr.observe(0, 1)
    assert tr.version_space_size == 2 and 0 not in tr.unqueried.tolist()
    rep = tr.score_turn(0, True, True)
    assert rep["exact_selected_eig"] == 0.0 and rep["eig_optimal"] is False
    assert rep["eig_regret"] == rep["exact_max_eig"]           # max over the still-unqueried actions


def test_matches_stage1_oracle_diagnostics(episodes):
    """Replaying a Stage-1 oracle rollout through the tracker reproduces its agree/regret numbers."""
    from circuit_validation import run_episode
    from exact_eig_diagnostics import EIGTracker
    from interactive_environment import hypothesis_space
    ep = episodes[0]
    traj = run_episode(ep, "oracle", seed=5, turns=18)
    tr = EIGTracker(hypothesis_space(ep["inventory"])[1])
    for (a, y), agree, regret, chosen in zip(traj["interactions"], traj["agree"], traj["regret_bits"],
                                             traj["eig_chosen_bits"]):
        s = tr.score_turn(a, True, False)
        assert s["eig_optimal"] == bool(agree)
        assert abs(s["eig_regret"] - regret) < 1e-9 and abs(s["exact_selected_eig"] - chosen) < 1e-9
        tr.observe(a, y)
    assert tr.version_space_size == int(traj["n_consistent"][18])
