"""Exact ties (regression for Job M-A 523492): with 1-decimal theta and <= 2-decimal scores, mathematically equal utilities must
compare equal, so tied optima are recorded as a set, tie-aware Success@10 accepts every tied movie, and the D1 user answers
'No Preference' on a tied seen pair.  Before movie_task.UTILITY_DECIMALS, float64 noise broke ~40 % of the exact ties."""
import numpy as np
import pytest

from movie_task import ALL_PAIRS, UTILITY_DECIMALS, answer_for_pair, episode_from_row, optimal_unseen, score_recommendation, utilities
from movie_environment import MovieEnvironment

from conftest import DEBUG_BANK

# unseen movies 34 and 28 of episode main_s0214_u01 (episode_bank_main, Job M-A 523492): exact utility 3.253 for both, but the
# float64 dot products were 3.253 and 3.2529999999999997, so only movie 34 was recorded as optimal and every teacher that
# recommended movie 28 was scored as a failure
THETA = [0.3, 0.5, 0.0, 0.3, 0.4, 0.5, 0.3, 0.4]
MOVIE_34 = [0.99, 0.76, 0.71, 0.79, 1.65, 2.35, 0.76, 0.69]
MOVIE_28 = [0.94, 2.25, 1.07, 0.66, 1.08, 1.26, 0.78, 0.88]
OTHER = [0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60]


def _exact_int_utilities(theta, scores):
    th = np.round(np.asarray(theta) * 10).astype(np.int64)
    sc = np.round(np.asarray(scores) * 100).astype(np.int64)
    return sc @ th                                        # units of 1e-3, exact


def test_hand_made_exact_tie_is_preserved():
    raw = np.asarray([MOVIE_34, MOVIE_28, OTHER], dtype=np.float64) @ np.asarray(THETA, dtype=np.float64)
    assert raw[0] != raw[1], "the unrounded float64 products differ by one ulp (the bug being guarded against)"
    u = utilities(THETA, [MOVIE_34, MOVIE_28, OTHER])
    assert u[0] == u[1] == 3.253 and UTILITY_DECIMALS == 9
    assert optimal_unseen(u) == ([0, 1], 3.253)
    for k in (0, 1):
        sc = score_recommendation(u, k)
        assert sc["success"] and sc["rank"] == 1 and sc["norm_rank"] == 0.0 and sc["norm_regret"] == 0.0 and sc["n_optimal"] == 2
    assert score_recommendation(u, 0)["top1_stage1"] and not score_recommendation(u, 1)["top1_stage1"]   # first index, Stage-1 def.
    assert not score_recommendation(u, 2)["success"]
    assert answer_for_pair(u[0], u[1]) == "No Preference" and answer_for_pair(u[0], u[2]) == "Yes" and answer_for_pair(u[2], u[1]) == "No"


def test_every_exact_tie_in_the_debug_bank_is_recognised():
    """Data-driven: integer arithmetic is the ground truth for ties; utilities() must agree everywhere."""
    import json
    n_pairs = n_top = 0
    for split in ("train", "val", "synthetic_test"):
        with open(f"{DEBUG_BANK}/{split}.jsonl") as f:
            rows = [json.loads(l) for l in f if l.strip()]
        for r in rows:
            for key in ("seen_movies_attribute_scores", "unseen_movies_attribute_scores"):
                exact = _exact_int_utilities(r["theta_star"], r[key])
                u = utilities(r["theta_star"], r[key])
                assert np.array_equal(np.round(u * 1000).astype(np.int64), exact)
                for i, j in ALL_PAIRS if key.startswith("seen") else ():
                    tied = exact[i] == exact[j]
                    n_pairs += tied
                    assert (u[i] == u[j]) == tied and (answer_for_pair(u[i], u[j]) == "No Preference") == tied
                if key.startswith("unseen"):
                    best, _ = optimal_unseen(u)
                    assert best == [int(k) for k in np.flatnonzero(exact == exact.max())]
                    n_top += len(best) > 1
    assert n_pairs >= 10                                  # the debug bank contains float-fragile tied seen pairs (14 in train)


def test_environment_answers_no_preference_on_a_tied_pair():
    import json
    with open(f"{DEBUG_BANK}/train.jsonl") as f:
        row = json.loads(f.readline())                    # debug_s0000_u00: seen pair (10, 11) is an exact tie broken by float noise
    exact = _exact_int_utilities(row["theta_star"], row["seen_movies_attribute_scores"])
    tied = [(i, j) for i, j in ALL_PAIRS if exact[i] == exact[j]]
    assert (10, 11) in tied
    env = MovieEnvironment(episode_from_row(row, 0), user_model="deterministic")
    for i, j in tied[:3]:
        h = env.ask_idx(i, j)
        assert h["valid"] and h["answer"] == "No Preference" and h["u_i"] == h["u_j"]
    assert env.rates()["no_preference_rate"] == 1.0
