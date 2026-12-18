"""CPU test for compare_runs.py: paired statistics between conditions of two different run directories."""
import json
import os

import pytest

from helpers import run_mock_records, synthetic_condition, write_condition


def test_compare_runs_across_two_directories(tmp_path, test_cfg, episodes, prompts):
    import compare_runs as cr
    templates, _, _ = run_mock_records(episodes, prompts["v1"], test_cfg, condition="elbo_eig_student")   # a v1-protocol condition of the gate config
    a_dir, b_dir, n = str(tmp_path / "run_v1"), str(tmp_path / "run_v2"), 40
    write_condition(a_dir, "base", synthetic_condition(templates, "base", n, lambda i: i % 8 == 0), test_cfg)
    write_condition(a_dir, "elbo_eig_student", synthetic_condition(templates, "elbo_eig_student", n, lambda i: i % 4 == 0), test_cfg)
    write_condition(b_dir, "elbo_eig_student_v2", synthetic_condition(templates, "elbo_eig_student_v2", n, lambda i: i % 2 == 0), test_cfg)
    md = str(tmp_path / "cross" / "paired.md")
    assert cr.main(["--a", a_dir, "--b", b_dir, "--pair", "elbo_eig_student_v2", "elbo_eig_student", "v2 vs v1",
                    "--pair", "elbo_eig_student_v2", "base", "v2 vs v1 base", "--title", "test", "--out", md, "--samples", "200"]) == 0
    text = open(md).read()
    assert "Paired comparison across runs: test" in text and "| v2 vs v1 base |" in text
    j = json.load(open(os.path.join(os.path.dirname(md), "paired.json")))
    assert j["n_rows"] == n and [p["label"] for p in j["pairs"]] == ["v2 vs v1", "v2 vs v1 base"]
    c = j["pairs"][0]["comparison"]
    assert c["counts"] == {"both_correct": 10, "b_only_correct": 10, "a_only_correct": 0, "both_wrong": 20, "n": n}
    assert abs(c["bootstrap"]["success_diff_b_minus_a"]["mean"] - 0.25) < 1e-9
    assert c["mcnemar_exact"]["p_value"] < 0.01
    c2 = j["pairs"][1]["comparison"]["counts"]
    assert c2["b_only_correct"] == 15 and c2["a_only_correct"] == 0 and c2["both_correct"] == 5
    assert j["pairs"][0]["aggregate_b"]["success_at_10"] == 0.5 and j["pairs"][0]["aggregate_a"]["success_at_10"] == 0.25
    # a run that evaluated a different row set is refused and nothing is written
    bad = str(tmp_path / "run_bad")
    write_condition(bad, "elbo_eig_student", synthetic_condition(templates, "elbo_eig_student", n - 1, lambda i: True), test_cfg)
    with pytest.raises(RuntimeError):
        cr.main(["--a", bad, "--b", b_dir, "--pair", "elbo_eig_student_v2", "elbo_eig_student", "x", "--out", str(tmp_path / "bad.md"), "--samples", "50"])
    assert not os.path.exists(str(tmp_path / "bad.md"))
