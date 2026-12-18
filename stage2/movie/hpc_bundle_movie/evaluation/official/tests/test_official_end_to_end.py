"""evaluate_official_movie.main (smoke + full) with the mock model on 3 rows, metrics recomputed from the episode
files == metrics.json, compare + report on the produced output dir."""
import glob
import json
import os

import pytest

from helpers import MockModel, MockTokenizer, make_policy, write_test_config


@pytest.fixture(scope="module")
def e2e(tmp_path_factory, cfg, episodes, prompts, monkeypatch_module):
    import compare_multi_conditions as C
    import evaluate_official_movie as E
    from model_loader import tokenizer_fingerprint
    root = tmp_path_factory.mktemp("e2e")
    cfg_path, tcfg = write_test_config(cfg, str(root / "out"), str(root / "students"), ["base", "elbo_eig_student"],
                                       overrides={"expected_official_rows": 3})      # E.EXPECTED_ROWS is patched to 3 below
    policy = make_policy(episodes, prompts)
    monkeypatch_module.setattr(E, "EXPECTED_ROWS", 3)
    monkeypatch_module.setattr(C, "EXPECTED_ROWS", 3)
    monkeypatch_module.setattr(E, "load_tokenizer", lambda cfg: MockTokenizer())
    monkeypatch_module.setattr(E, "training_tokenizer_fingerprint", lambda cfg, cond: (tokenizer_fingerprint(MockTokenizer()), "mock-tokenizer"))
    monkeypatch_module.setattr(E, "load_model", lambda cfg, cond, device: MockModel(policy, with_adapter=(cond != "base")))
    rc = {}
    for cond in ("base", "elbo_eig_student"):
        rc[("smoke", cond)] = E.main(["--config", cfg_path, "--condition", cond, "--mode", "smoke", "--device", "cpu", "--limit", "3"])
        rc[("full", cond)] = E.main(["--config", cfg_path, "--condition", cond, "--mode", "full", "--device", "cpu"])
    return {"root": str(root / "out"), "cfg_path": cfg_path, "cfg": tcfg, "rc": rc}


@pytest.fixture(scope="module")
def monkeypatch_module():
    from _pytest.monkeypatch import MonkeyPatch
    mp = MonkeyPatch()
    yield mp
    mp.undo()


def test_main_runs_and_writes_outputs(e2e):
    assert all(v == 0 for v in e2e["rc"].values()), e2e["rc"]
    root = e2e["root"]
    for cond in ("base", "elbo_eig_student"):
        assert json.load(open(os.path.join(root, "smoke", cond, "smoke_report.json")))["status"] == "PASS"
        d = os.path.join(root, cond)
        assert sorted(os.path.basename(p) for p in glob.glob(os.path.join(d, "episodes", "*.json"))) == ["row_0000.json", "row_0001.json", "row_0002.json"]
        for fn in ("trajectories.jsonl", "metrics.json", "run_meta.json"):
            assert os.path.exists(os.path.join(d, fn)), fn
        meta = json.load(open(os.path.join(d, "run_meta.json")))
        assert meta["adapter_attached"] == (cond != "base") and meta["question_budget"] == 10 and "code_sha256" in meta
        assert set(meta["code_sha256"]) >= {"evaluate_official_movie.py", "interactive_environment.py", "metrics.py", "model_loader.py"}
    for fn in ("frozen_input_hashes.json", "evaluation_protocol.json", "evaluation_config.yaml"):
        assert os.path.exists(os.path.join(root, fn)), fn
    h = json.load(open(os.path.join(root, "frozen_input_hashes.json")))
    assert h["prompt_template_sha256"] == e2e["cfg"]["expected_prompt_template_sha256"] and len(h["students"]["elbo_eig_student"]["adapter_model_sha256"]) == 64
    assert set(h["reused_frozen_code_sha256"]) == {"sft_format.py", "movie_task.py", "movie_environment.py", "particle_eig_diagnostics.py"}


def test_metrics_recomputed_from_episode_files(e2e):
    from metrics import aggregate, by_tie_group
    root = e2e["root"]
    for cond in ("base", "elbo_eig_student"):
        d = os.path.join(root, cond)
        files = sorted(glob.glob(os.path.join(d, "episodes", "row_*.json")))
        recs = [json.load(open(p)) for p in files]
        traj = [json.loads(l) for l in open(os.path.join(d, "trajectories.jsonl"))]
        assert traj == recs
        m = json.load(open(os.path.join(d, "metrics.json")))
        again = json.loads(json.dumps(by_tie_group(recs)))
        assert m["overall"] == again["overall"]
        for g in ("untied_optimum", "tied_optimum"):
            assert (g in m) == (g in again) and m.get(g) == again.get(g)
        o = m["overall"]
        assert o["n_episodes"] == 3 and o["success_at_10"] == pytest.approx(1 / 3) and o["final_parse_rate"] == pytest.approx(2 / 3)
        assert o["valid_question_rate"] == pytest.approx(0.9) and o["repeated_question_rate"] == pytest.approx(0.1)
        assert o["invalid_question_rate"] == pytest.approx(0.1) and o["distinct_pairs_per_episode"] == 8.0
        assert o["valid_new_question_rate"] + o["invalid_question_rate"] + o["repeated_question_rate"] == pytest.approx(1.0)
        assert len(o["ref_eig_optimal_rate_by_query"]) == 10 and len(o["ref_p_best_by_turn"]) == 11
        assert m["bootstrap"]["success_at_10"]["n_boot"] == 10000 and m["bootstrap"]["success_at_10"]["mean"] == pytest.approx(1 / 3)
        assert m["condition"] == cond and m["mean_episode_wall_time_s"] > 0


def test_full_rerun_is_immutable(e2e):
    import evaluate_official_movie as E
    with pytest.raises(RuntimeError, match="immutable"):
        E.main(["--config", e2e["cfg_path"], "--condition", "base", "--mode", "full", "--device", "cpu"])


def test_compare_and_report_on_produced_outputs(e2e):
    import compare_multi_conditions as C
    import report_multi_evaluation as R
    res = C.build(e2e["cfg_path"], e2e["root"], write=True)
    assert list(res["comparisons"]) == ["elbo_eig_student_vs_base"]
    v = res["comparisons"]["elbo_eig_student_vs_base"]
    assert v["counts"] == {"both_correct": 1, "b_only_correct": 0, "a_only_correct": 0, "both_wrong": 2, "n": 3}
    assert v["mcnemar_exact"]["p_value"] == 1.0 and v["bootstrap"]["success_diff_b_minus_a"]["mean"] == 0.0
    assert list(res["key_contrasts"]) == ["elbo_eig_student_vs_base"]
    assert "| 8B ← ELBO+EIG |" in res["table"] and "## Key contrasts" in res["table"] and "## By tied / untied optimum" in res["table"]
    for fn in ("overall_results.json", "paired_comparison.json", "results_table.md"):
        assert os.path.exists(os.path.join(e2e["root"], fn)), fn
    assert R.main(["--config", e2e["cfg_path"]]) == 0
    txt = open(os.path.join(e2e["root"], "evaluation_report.md")).read()
    assert "OFFICIAL EVALUATION COMPLETE" in txt and "8B ← ELBO+EIG" in txt and "### Key contrasts" in txt and "p(best) by turn" in txt
    with pytest.raises(RuntimeError, match="immutable"):
        C.main(["--config", e2e["cfg_path"]])
