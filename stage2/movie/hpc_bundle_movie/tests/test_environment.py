import json

import numpy as np
import pytest

from movie_environment import MovieEnvironment
from movie_task import INVALID_FEEDBACK, answer_for_pair, episode_from_row, score_recommendation

from conftest import DEBUG_BANK


def _ep():
    with open(f"{DEBUG_BANK}/train.jsonl") as f:
        raw = json.loads(f.readline())
    return raw, episode_from_row(raw, 0)


def test_deterministic_answers_and_rates():
    raw, ep = _ep()
    env = MovieEnvironment(ep)
    u = np.asarray(raw["u_seen"])
    i, j = int(np.argmax(u)), int(np.argmin(u))
    assert env.ask_idx(i, j)["answer"] == "Yes"
    r2 = env.ask_idx(j, i)
    assert r2["answer"] == "No" and r2["repeated"] is True          # same unordered pair, consistent answer
    r = env.ask_idx(i, j)
    assert r["repeated"] is True and r["answer"] == "Yes"
    bad = env.ask_idx(i, i)
    assert bad["valid"] is False and bad["feedback"] == INVALID_FEEDBACK
    rates = env.rates()
    assert rates["valid_question_rate"] == 0.75 and rates["repeated_question_rate"] == 0.5 and rates["distinct_pairs"] == 1
    assert answer_for_pair(1.0, 1.0) == "No Preference" and answer_for_pair(1.0, 1.05, eps=0.1) == "No Preference"


def test_title_api_and_budget():
    raw, ep = _ep()
    env = MovieEnvironment(ep)
    a, b = raw["seen_movies_names"][0], raw["seen_movies_names"][1]
    r = env.ask_titles(a, "  " + b + " ")
    assert r["valid"] and r["title_a"] == a and r["title_b"] == b
    assert env.ask_titles(a, raw["unseen_movies_names"][0])["valid"] is False     # unseen title not askable
    assert env.ask_titles(a, a)["valid"] is False
    assert env.ask_titles(None, b)["valid"] is False
    for _ in range(6):
        env.ask_titles(a, b)
    assert env.budget_exhausted
    with pytest.raises(AssertionError):
        env.ask_titles(a, b)
    best = raw["best_unseen_idx"][0]
    res = env.recommend_title(raw["unseen_movies_names"][best])
    assert res["success"] and res["rank"] == 1 and res["norm_regret"] == 0.0 and res["final_parse_success"]
    res = env.recommend_title("Not A Movie")
    assert not res["success"] and res["norm_rank"] == 1.0 and res["final_parse_success"] is False


def test_score_recommendation_ties():
    u = np.array([1.0, 3.0, 3.0, 2.0])
    r1, r2 = score_recommendation(u, 1), score_recommendation(u, 2)
    assert r1["success"] and r2["success"] and r1["top1_stage1"] and not r2["top1_stage1"]
    assert r1["rank"] == r2["rank"] == 1 and r1["n_optimal"] == 2
    r3 = score_recommendation(u, 3)
    assert r3["rank"] == 3 and abs(r3["norm_rank"] - 2 / 3) < 1e-12 and abs(r3["norm_regret"] - 0.5) < 1e-9
    assert score_recommendation(u, None)["norm_regret"] == 1.0


def test_bradley_terry_user_reproducible():
    raw, ep = _ep()
    e1 = MovieEnvironment(ep, user_model="bradley_terry", tau=0.1, seed=5)
    e2 = MovieEnvironment(ep, user_model="bradley_terry", tau=0.1, seed=5)
    a1 = [e1.ask_idx(k, k + 1)["answer"] for k in range(8)]
    a2 = [e2.ask_idx(k, k + 1)["answer"] for k in range(8)]
    assert a1 == a2 and set(a1) <= {"Yes", "No"}
