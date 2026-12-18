"""Smoke on the first 5 official rows for the three methods with full turn traces (plan section 20)."""
import json
import os

import numpy as np
import pytest

from data import load_official_rows
from run_eval import DEFAULTS, main as run_main, run_episode

import beliefs as _b
STEPS = _b.ELBO_STEPS_DEFAULT
LR = _b.ELBO_LR_DEFAULT


def _cfg(**kw):
    c = {"max_turns": 40, "beta": 1.0, "epsilon": 1e-6, "elbo_steps": STEPS, "elbo_lr": LR, "commit_threshold": 0.999}
    c.update(kw)
    return c


def test_smoke_first_five_rows_all_methods(capsys):
    rows = load_official_rows(5)
    for method in ("exact_eig", "elbo_eig", "elbo_random"):
        for r in rows:
            rec = run_episode(r, method, 0, _cfg())
            guesses = [t["guess"] for t in rec["turns"]]
            assert len(set(guesses)) == len(guesses) and all(g in r["wordle_vocab"] for g in guesses)      # legal, no repeats
            assert rec["solved"] and rec["attempts"] <= 40 and rec["final_guess"] == r["secret_word"]
            assert all(t["q_secret_before"] > 0 for t in rec["turns"])                                       # secret never eliminated
            assert rec["turns"][-1]["feedback_code"] == 242
            if method != "exact_eig":
                assert rec["elbo_max_kl_to_analytic"] is None or rec["elbo_max_kl_to_analytic"] < 1e-3
            with capsys.disabled():
                trace = " | ".join(f"{t['turn']}:{t['guess']}:{''.join(map(str, t['feedback']))}{'*' if t['commit'] else ''}" for t in rec["turns"])
                print(f"\n{method:12s} ep{r['episode_id']} secret={r['secret_word']} attempts={rec['attempts']}  {trace}")


def test_exact_commits_when_one_candidate_left():
    rows = load_official_rows(3)
    for r in rows:
        rec = run_episode(r, "exact_eig", 0, _cfg())
        for t in rec["turns"]:
            if t["n_consistent_before"] == 1:
                assert t["commit"] and t["guess"] == r["secret_word"]


def test_deterministic_methods_seed_invariant_and_random_varies():
    r = load_official_rows(1)[0]
    for method in ("exact_eig", "elbo_eig"):
        a = run_episode(r, method, 0, _cfg()); b = run_episode(r, method, 3, _cfg())
        assert [t["guess"] for t in a["turns"]] == [t["guess"] for t in b["turns"]]
    firsts = {run_episode(r, "elbo_random", s, _cfg())["first_guess"] for s in range(5)}
    assert len(firsts) >= 2


def test_cli_writes_records_and_resumes(tmp_path):
    out = str(tmp_path / "exact")
    assert run_main(["--method", "exact_eig", "--seeds", "0", "1", "--limit", "2", "--workers", "1", "--out", out]) == 0
    recs = [json.loads(l) for l in open(os.path.join(out, "episodes.jsonl"))]
    assert len(recs) == 4 and {(r["episode_id"], r["seed"]) for r in recs} == {(0, 0), (0, 1), (1, 0), (1, 1)}
    info = json.load(open(os.path.join(out, "run_info.json")))
    assert info["dataset"]["revision"] and info["config"]["max_turns"] == 40 and "run_eval.py" in info["code_sha256"]
    assert run_main(["--method", "exact_eig", "--seeds", "0", "1", "--limit", "2", "--workers", "1", "--out", out]) == 0
    assert len([l for l in open(os.path.join(out, "episodes.jsonl")) if l.strip()]) == 4                     # resume: nothing re-run


def test_elbo_eig_tracks_exact_on_first_rows():
    """With uniform-on-version-space beliefs and the ELBO tie tolerance, ELBO+EIG makes the same guesses as exact Bayes
    on the first official rows (the smoothing noise must not turn exact ties into diagnostic guesses)."""
    for r in load_official_rows(5):
        a = run_episode(r, "exact_eig", 0, _cfg())
        b = run_episode(r, "elbo_eig", 0, _cfg())
        assert [t["guess"] for t in a["turns"]] == [t["guess"] for t in b["turns"]], r["episode_id"]
