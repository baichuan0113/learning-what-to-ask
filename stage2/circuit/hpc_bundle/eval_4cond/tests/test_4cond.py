"""CPU tests for the four-condition official-300 evaluation (config, reuse verification/copy/smoke-check, pairwise stats, Slurm script)."""
import json
import os
import shutil

import pytest

from eval_4cond.tests.conftest import BUNDLE, CONFIG4, CONFIG_E70, E4

EXPECTED = ["base", "elbo_random_student", "elbo_eig_student", "exact_bayes_eig_student"]


def test_config_four_conditions(cfg4):
    from model_loader import conditions_of, student_info
    assert conditions_of(cfg4) == EXPECTED
    assert student_info(cfg4, "base") is None
    for c in EXPECTED[1:]:
        s = student_info(cfg4, c)
        assert os.path.exists(os.path.join(s["adapter"], "adapter_model.safetensors")), c
        assert os.path.exists(s["training_report"]) and os.path.isdir(s["training_tokenizer"]), c
        assert s["display"].startswith("8B ← ")
    adapters = {student_info(cfg4, c)["adapter"] for c in EXPECTED[1:]}
    assert len(adapters) == 3, "three distinct adapters"
    assert cfg4["output_dir"].endswith("eval_official300_4cond_seed0")


def test_config_protocol_identical_to_e70(cfg4):
    import yaml
    e70 = yaml.safe_load(open(CONFIG_E70))
    for k in ("decoding", "query_budget", "smoke", "bootstrap", "base_model", "official_manifest", "expected_manifest_file_sha256",
              "prompt_dir", "expected_prompt_template_sha256", "frozen_sha256_list", "local_files_only"):
        assert cfg4[k] == e70[k], k
    assert e70["students"]["elbo_eig_student"]["adapter"] == cfg4["students"]["elbo_eig_student"]["adapter"]
    assert cfg4["reuse"]["conditions"] == ["base", "elbo_eig_student"]
    assert cfg4["reuse"]["source_dir"] == e70["output_dir"]


def test_reuse_verify_real_e70(cfg4, e70_root):
    from reuse_conditions import all_ok, verify_source
    for c in cfg4["reuse"]["conditions"]:
        V = verify_source(cfg4, c)
        bad = {k: v for k, v in V.items() if not v["ok"]}
        assert all_ok(V), bad
        assert "cross-check run: row-for-row identical model outputs and scores" in V


def _fake_source(tmp_path, e70_root, cond="base"):
    """A private copy of one E70 condition that looks like a completed source run."""
    src = tmp_path / "src"
    src.mkdir()
    for fn in ("overall_results.json", "frozen_input_hashes.json"):
        shutil.copy2(os.path.join(e70_root, fn), src / fn)
    shutil.copytree(os.path.join(e70_root, cond), src / cond)
    return str(src)


def test_reuse_verify_detects_tampering(cfg4, e70_root, tmp_path):
    from reuse_conditions import all_ok, verify_source
    src = _fake_source(tmp_path, e70_root, "base")
    assert all_ok(verify_source(cfg4, "base", src_root=src, cross_root=""))
    ep = os.path.join(src, "base", "episodes", "row_00007.json")
    r = json.load(open(ep))
    r["success_at_18"] = 1 - int(r["success_at_18"])
    json.dump(r, open(ep, "w"))
    V = verify_source(cfg4, "base", src_root=src, cross_root="")
    assert not V["trajectories.jsonl == episode files"]["ok"]
    assert not V["metrics.json == recomputed from the episode files (overall + per inventory)"]["ok"]
    # cross-check against the untouched real run must also flag the tampered row
    V2 = verify_source(cfg4, "base", src_root=src, cross_root=e70_root)
    assert not V2["cross-check run: row-for-row identical model outputs and scores"]["ok"]
    assert "row 7" in V2["cross-check run: row-for-row identical model outputs and scores"]["detail"]


def test_reuse_copy_idempotent_and_smoke_check(cfg4, e70_root, tmp_path):
    from reuse_conditions import copy_condition, load_episode_records, smoke_check, verify_source
    src = _fake_source(tmp_path, e70_root, "base")
    dst = str(tmp_path / "dst")
    V = verify_source(cfg4, "base", src_root=src, cross_root="")
    man = copy_condition(cfg4, "base", dst_root=dst, src_root=src, checks=V)
    assert man["schema_version"] == "circuit_llm_eval_reuse_v1" and man["n_files"] == 303 and man["source_slurm_job_id"] == "519561"
    assert os.path.exists(os.path.join(dst, "base", "metrics.json")) and os.path.exists(os.path.join(dst, "base", "reuse_manifest.json"))
    man2 = copy_condition(cfg4, "base", dst_root=dst, src_root=src)          # second call: verify-only, same manifest
    assert man2["copied_utc"] == man["copied_utc"]
    recs = load_episode_records(os.path.join(dst, "base"), "base")
    assert len(recs) == 300
    # fresh smoke rows identical -> PASS
    os.makedirs(os.path.join(dst, "smoke", "base"))
    with open(os.path.join(dst, "smoke", "base", "trajectories.jsonl"), "w") as f:
        for r in recs[:4]:
            f.write(json.dumps(r) + "\n")
    res = smoke_check(cfg4, "base", dst_root=dst)
    assert res["status"] == "PASS" and res["n_identical"] == 4 and os.path.exists(os.path.join(dst, "base", "reuse_smoke_check.json"))
    # one changed model output -> FAIL naming the row/turn/field
    r3 = json.loads(json.dumps(recs[3]))
    r3["turns"][5]["raw_model_output"] = r3["turns"][5]["raw_model_output"] + " "
    with open(os.path.join(dst, "smoke", "base", "trajectories.jsonl"), "w") as f:
        for r in recs[:3] + [r3]:
            f.write(json.dumps(r) + "\n")
    res = smoke_check(cfg4, "base", dst_root=dst)
    assert res["status"] == "FAIL" and res["mismatches"] == ["row 3: turn 6 raw_model_output"]
    # a tampered existing copy is refused
    p = os.path.join(dst, "base", "episodes", "row_00000.json")
    open(p, "a").write("\n")
    with pytest.raises(RuntimeError, match="NOT a byte-identical reuse copy"):
        copy_condition(cfg4, "base", dst_root=dst, src_root=src)


def test_pairwise_comparisons_four_conditions(cfg4, e70_root, tmp_path):
    """compare_multi_conditions on four conditions: 6 ordered pairs, paired counts consistent."""
    from compare_multi_conditions import build
    root = tmp_path / "root"
    for c in ("base", "elbo_eig_student"):
        (root / c).mkdir(parents=True)
        shutil.copy2(os.path.join(e70_root, c, "trajectories.jsonl"), root / c / "trajectories.jsonl")
    rows = [json.loads(l) for l in open(os.path.join(e70_root, "elbo_eig_student", "trajectories.jsonl"))]
    for c in ("elbo_random_student", "exact_bayes_eig_student"):
        (root / c).mkdir()
        with open(root / c / "trajectories.jsonl", "w") as f:
            for r in rows:
                r2 = dict(r, model_condition=c)
                if c == "elbo_random_student" and r2["official_row_idx"] % 10 == 0:      # make 30 rows fail
                    r2["success_at_18"] = 0
                f.write(json.dumps(r2) + "\n")
    res = build(CONFIG4, str(root), write=False)
    keys = list(res["comparisons"])
    assert keys == ["elbo_random_student_vs_base", "elbo_eig_student_vs_base", "exact_bayes_eig_student_vs_base",
                    "elbo_eig_student_vs_elbo_random_student", "exact_bayes_eig_student_vs_elbo_random_student",
                    "exact_bayes_eig_student_vs_elbo_eig_student"]
    same = res["comparisons"]["exact_bayes_eig_student_vs_elbo_eig_student"]
    assert same["counts"]["b_only_correct"] == 0 and same["counts"]["a_only_correct"] == 0 and same["mcnemar_exact"]["p_value"] == 1.0
    eig_vs_rand = res["comparisons"]["elbo_eig_student_vs_elbo_random_student"]["counts"]
    assert eig_vs_rand["a_only_correct"] == 0 and eig_vs_rand["b_only_correct"] > 0
    assert res["overall"]["conditions_order"] == EXPECTED
    assert "| 8B ← ELBO+Random |" in res["table"] and "| 8B ← Exact-Bayes+EIG |" in res["table"]


def test_slurm_script_shape(cfg4):
    s = open(os.path.join(E4, "scripts", "stage2_circuit_eval_4cond_official300.sbatch")).read()
    body = "\n".join(l for l in s.splitlines() if not l.lstrip().startswith("#"))
    assert "--gres=gpu:2" in s and "--partition=short" in s and "--time=04:00:00" in s
    for c in EXPECTED:
        assert f"--condition {c} --mode smoke" in body, c
    for c in ("elbo_random_student", "exact_bayes_eig_student"):
        assert f"--condition {c} --mode full" in body, c
    for c in ("base", "elbo_eig_student"):
        assert f"--condition {c} --mode full" not in body, c
    assert "--mode copy" in body and "--mode smoke-check" in body and "write_4cond_summary.py" in body
    assert "sbatch " not in body
    link = "/path/to/REPO_ROOT/scripts/stage2_circuit_eval_4cond_official300.sbatch"
    assert os.path.islink(link) and os.path.realpath(link) == os.path.realpath(os.path.join(E4, "scripts", "stage2_circuit_eval_4cond_official300.sbatch"))


def test_summary_writer_runs_partially(tmp_path):
    from write_4cond_summary import main
    out = tmp_path / "summary.md"
    assert main(["--out", str(out)]) == 0
    txt = out.read_text()
    assert "## Teachers on the synthetic train episodes" in txt and "| ELBO+Random |" in txt
    assert "## Students" in txt and "| D2 |" in txt and "| D3 |" in txt
