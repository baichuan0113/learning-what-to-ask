import os

import numpy as np
import pytest

from evaluation.tests.helpers import fake_record


def test_mcnemar_exact_values():
    from metrics import mcnemar_exact
    assert mcnemar_exact(0, 0)["p_value"] == 1.0
    r = mcnemar_exact(5, 1)
    assert abs(r["p_value"] - 2 * (1 + 6) / 64) < 1e-12 and r["n_discordant"] == 6
    assert mcnemar_exact(3, 3)["p_value"] == 1.0
    assert mcnemar_exact(20, 0)["p_value"] == pytest.approx(2 / 2 ** 20)


def test_bootstrap_ci():
    from metrics import bootstrap_ci
    x = [1.0] * 30 + [0.0] * 70
    r = bootstrap_ci(x, n_boot=2000, seed=0)
    assert r["mean"] == 0.3 and r["ci_low"] < 0.3 < r["ci_high"] and r["n_boot"] == 2000
    r2 = bootstrap_ci(x, n_boot=2000, seed=0)
    assert r == r2                                   # seeded => reproducible


def test_paired_row_ids(episodes):
    from metrics import pair_records, paired_counts
    base = [fake_record("base", e, success=(i % 3 == 0)) for i, e in enumerate(episodes[:12])]
    stud = [fake_record("elbo_eig_student", e, success=(i % 2 == 0)) for i, e in enumerate(episodes[:12])]
    pairs = pair_records(base, stud)
    assert [p["official_row_idx"] for p in pairs] == list(range(12))
    c = paired_counts(pairs)
    assert c["both_correct"] == 2 and c["student_only_correct"] == 4 and c["base_only_correct"] == 2 \
        and c["both_wrong"] == 4 and c["n"] == 12
    with pytest.raises(RuntimeError, match="row-id mismatch"):
        pair_records(base, stud[:11])
    with pytest.raises(RuntimeError, match="duplicate"):
        pair_records(base + base[:1], stud + stud[:1])


def test_aggregate_rates(episodes):
    from metrics import aggregate
    recs = [fake_record("base", e, success=True, valid_turns=12) for e in episodes[:5]]
    a = aggregate(recs)
    assert a["n_episodes"] == 5 and a["success_at_18"] == 1.0 and a["final_parse_success_rate"] == 1.0
    assert abs(a["valid_query_rate"] + a["invalid_query_rate"] + a["repeated_query_rate"] - 1) < 1e-12
    assert a["invalid_query_rate"] == pytest.approx(6 / 18) and a["query_parse_failures"] == 30
    assert a["unique_valid_queries_per_episode"] == 12 and len(a["eig_optimal_rate_by_turn"]) == 18
    bad = [fake_record("base", e, success=True, final_ok=False) for e in episodes[:3]]
    b = aggregate(bad)
    assert b["success_at_18"] == 0.0 and b["bit_accuracy_at_18"] == 0.0 and b["final_parse_failures"] == 3


def test_compare_conditions_end_to_end(tmp_path, episodes):
    import json
    from compare_conditions import build
    from evaluation.tests.helpers import CONFIG_PATH
    root = tmp_path / "eval"
    for cond, mod in (("base", 4), ("elbo_eig_student", 2)):
        d = root / cond
        d.mkdir(parents=True)
        with open(d / "trajectories.jsonl", "w") as f:
            for i, e in enumerate(episodes):
                f.write(json.dumps(fake_record(cond, e, success=(i % mod == 0))) + "\n")
    res = build(CONFIG_PATH, str(root), write=True)
    c = res["paired"]["counts"]
    assert c["n"] == 300 and c["both_correct"] == 75 and c["student_only_correct"] == 75 and c["base_only_correct"] == 0
    assert res["paired"]["mcnemar_exact"]["p_value"] < 1e-6
    assert set(res["overall"]["conditions"]["base"]["per_inventory"]) == {"3/3/0", "3/3/1", "1/5/2"}
    assert (root / "overall_results.json").exists() and (root / "results_table.md").exists()
    # short condition must STOP
    with open(root / "base" / "trajectories.jsonl", "w") as f:
        for i, e in enumerate(episodes[:299]):
            f.write(json.dumps(fake_record("base", e, success=False)) + "\n")
    with pytest.raises(RuntimeError, match="expected exactly 300"):
        build(CONFIG_PATH, str(root), write=False)
