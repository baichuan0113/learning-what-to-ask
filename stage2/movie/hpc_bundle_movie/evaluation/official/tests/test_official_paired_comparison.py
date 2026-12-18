"""McNemar / bootstrap toy cases, pairing checks, six-condition comparison on synthetic records."""
import math
import os

import pytest

from helpers import run_mock_records, synthetic_condition, write_condition, write_test_config


def test_mcnemar_exact_values():
    from metrics import mcnemar_exact
    assert mcnemar_exact(0, 0)["p_value"] == 1.0
    r = mcnemar_exact(5, 1)
    assert abs(r["p_value"] - 2 * (1 + 6) / 64) < 1e-12 and r["n_discordant"] == 6 and r["n_b_only"] == 5
    assert mcnemar_exact(3, 3)["p_value"] == 1.0
    assert mcnemar_exact(20, 0)["p_value"] == pytest.approx(2 / 2 ** 20)
    assert mcnemar_exact(1, 5)["p_value"] == mcnemar_exact(5, 1)["p_value"]
    # closed form 2 * P(X <= min(b, c)) capped at 1, X ~ Bin(b + c, 1/2)
    for b, c in ((7, 2), (12, 12), (30, 11), (0, 4)):
        n, k = b + c, min(b, c)
        expect = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
        assert mcnemar_exact(b, c)["p_value"] == pytest.approx(expect, rel=1e-9)
    assert "binomtest" in mcnemar_exact(2, 1)["method"]


def test_bootstrap_ci():
    from metrics import bootstrap_ci
    x = [1.0] * 30 + [0.0] * 70
    r = bootstrap_ci(x, n_boot=2000, seed=0)
    assert r["mean"] == 0.3 and r["ci_low"] < 0.3 < r["ci_high"] and r["n_boot"] == 2000 and r["level"] == 0.95
    assert r == bootstrap_ci(x, n_boot=2000, seed=0)              # seeded => reproducible
    assert bootstrap_ci([1.0] * 10, n_boot=100, seed=1) == {"mean": 1.0, "ci_low": 1.0, "ci_high": 1.0, "n": 10, "n_boot": 100, "seed": 1, "level": 0.95}


def test_pair_records_and_paired_bootstrap(episodes, prompts, test_cfg):
    from metrics import pair_records, paired_bootstrap, paired_counts
    recs, _, _ = run_mock_records(episodes, prompts, test_cfg)
    a = synthetic_condition(recs, "base", 12, lambda i: i % 3 == 0)
    b = synthetic_condition(recs, "elbo_eig_student", 12, lambda i: i % 2 == 0)
    pairs = pair_records(a, b)
    assert [p["official_row_idx"] for p in pairs] == list(range(12))
    c = paired_counts(pairs)
    assert c == {"both_correct": 2, "b_only_correct": 4, "a_only_correct": 2, "both_wrong": 4, "n": 12}
    bs = paired_bootstrap(pairs, 500, 0)
    assert bs["success_diff_b_minus_a"]["mean"] == pytest.approx((6 - 4) / 12)
    assert bs["norm_rank_diff_b_minus_a"]["mean"] == pytest.approx(sum(p["b_norm_rank"] - p["a_norm_rank"] for p in pairs) / 12)
    with pytest.raises(RuntimeError, match="row-id mismatch"):
        pair_records(a, b[:11])
    with pytest.raises(RuntimeError, match="duplicate"):
        pair_records(a + a[:1], b + b[:1])
    b2 = [dict(r) for r in b]
    b2[3]["theta_star"] = [0.0] * 8
    with pytest.raises(RuntimeError, match="row 3 differs"):
        pair_records(a, b2)


def test_compare_six_conditions(tmp_path, cfg, episodes, prompts, test_cfg, monkeypatch):
    import compare_multi_conditions as C
    from model_loader import conditions_of
    N = 60
    monkeypatch.setattr(C, "EXPECTED_ROWS", N)
    recs, _, _ = run_mock_records(episodes, prompts, test_cfg)
    conds = conditions_of(cfg)
    cfg_path, tcfg = write_test_config(cfg, str(tmp_path / "out"), str(tmp_path / "students"), conds)
    rules = {"base": lambda i: False, "elbo_eig_student": lambda i: i % 2 == 0, "elbo_random_student": lambda i: i % 4 == 0,
             "elbo_unc_student": lambda i: i % 3 == 0, "particle_bayes_eig_student": lambda i: i % 2 == 0,
             "llama31_70b_student": lambda i: i % 5 == 0}
    for c in conds:
        write_condition(str(tmp_path / "out"), c, synthetic_condition(recs, c, N, rules[c]), tcfg)
    res = C.build(cfg_path, str(tmp_path / "out"), write=True)
    assert len(res["comparisons"]) == 15 and res["overall"]["conditions_order"] == conds
    assert list(res["comparisons"])[:5] == [f"{c}_vs_base" for c in conds[1:]]
    keys = list(res["key_contrasts"])
    assert keys == [f"{c}_vs_base" for c in conds[1:]] + ["elbo_eig_student_vs_elbo_random_student", "elbo_eig_student_vs_elbo_unc_student",
                                                          "particle_bayes_eig_student_vs_elbo_eig_student", "llama31_70b_student_vs_elbo_eig_student"]
    same = res["comparisons"]["particle_bayes_eig_student_vs_elbo_eig_student"]
    assert same["counts"]["b_only_correct"] == same["counts"]["a_only_correct"] == 0 and same["mcnemar_exact"]["p_value"] == 1.0
    eig_vs_rand = res["key_contrasts"]["elbo_eig_student_vs_elbo_random_student"]
    assert eig_vs_rand["a"] == "elbo_random_student" and eig_vs_rand["b"] == "elbo_eig_student"
    assert eig_vs_rand["counts"]["a_only_correct"] == 0 and eig_vs_rand["counts"]["b_only_correct"] == 15 and eig_vs_rand["mcnemar_exact"]["p_value"] < 1e-3
    assert eig_vs_rand["bootstrap"]["success_diff_b_minus_a"]["ci_low"] > 0
    assert "value of EIG queries" in eig_vs_rand["label"] and "strong LLM teacher" in res["key_contrasts"]["llama31_70b_student_vs_elbo_eig_student"]["label"]
    base = res["overall"]["conditions"]["base"]
    assert base["overall"]["success_at_10"] == 0.0 and set(base["by_tie_group"]) == {"untied_optimum", "tied_optimum"}
    assert res["overall"]["n_tied_optimum"] == 2 and "tied_optimum" in same["by_tie_group"]
    for name in ("8B ← ELBO+EIG", "8B ← ELBO+Random", "8B ← ELBO+Uncertainty", "8B ← Particle-Bayes+EIG", "8B ← Llama-3.1-70B-Instruct", "Base Llama-3.1-8B-Instruct"):
        assert f"| {name} |" in res["table"], name
    assert os.path.exists(tmp_path / "out" / "overall_results.json") and os.path.exists(tmp_path / "out" / "results_table.md")
    # a short condition must STOP
    write_condition(str(tmp_path / "out"), "base", synthetic_condition(recs, "base", N - 1, rules["base"]), tcfg)
    with pytest.raises(RuntimeError, match=f"expected exactly {N}"):
        C.build(cfg_path, str(tmp_path / "out"), write=False)
