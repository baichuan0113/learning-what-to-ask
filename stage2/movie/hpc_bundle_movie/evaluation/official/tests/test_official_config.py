"""Frozen config, prompt hash, manifest, conditions / display names, Slurm script shape."""
import json
import os

from conftest import BUNDLE, OFFICIAL

EXPECTED = ["base", "elbo_eig_student", "elbo_random_student", "elbo_unc_student", "particle_bayes_eig_student", "llama31_70b_student"]


def test_prompt_hash_matches_load_prompts(cfg, prompts):
    from sft_format import load_prompts
    p = load_prompts()
    assert cfg["expected_prompt_template_sha256"] == p["template_sha256"] == prompts["template_sha256"]
    assert prompts["prompts"]["instruction"] == p["instruction"] and prompts["prompts"]["last_turn"] == p["last_turn"]


def test_official_manifest_1000_rows_and_hash(cfg, all_episodes):
    from interactive_environment import EXPECTED_ROWS, sha256_file
    path = os.path.join(BUNDLE, cfg["official_manifest"])
    m = json.load(open(path))
    assert m["num_rows"] == len(m["rows"]) == EXPECTED_ROWS == cfg["expected_official_rows"] == 1000
    assert sha256_file(path) == cfg["expected_manifest_file_sha256"]
    assert [e["row_idx"] for e in all_episodes] == list(range(1000))
    assert sum(e["n_optimal"] > 1 for e in all_episodes) == 7                    # 7 tied official rows by exact arithmetic (M-A 523630; plan D10 counted 3 with float ties)
    assert {e["tie_group"] for e in all_episodes} == {"untied_optimum", "tied_optimum"}


def test_wrong_row_count_stops(tmp_path, cfg):
    import pytest
    from interactive_environment import load_official_episodes
    m = json.load(open(os.path.join(BUNDLE, cfg["official_manifest"])))
    m["rows"] = m["rows"][:999]
    m["num_rows"] = 999
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(m))
    with pytest.raises(RuntimeError, match="STOP"):
        load_official_episodes(str(p))


def test_six_conditions_and_display_names(cfg):
    from master_trace_schema import TEACHER_DISPLAY
    from model_loader import conditions_of, student_info
    assert conditions_of(cfg) == EXPECTED
    assert student_info(cfg, "base") is None
    adapters = set()
    for c in EXPECTED[1:]:
        s = student_info(cfg, c)
        assert s["display"] == "8B ← " + TEACHER_DISPLAY[s["teacher"]], c
        assert s["adapter"].endswith("_llama31_8b_lora_seed0/adapter_final") and s["adapter"].startswith(os.path.join(BUNDLE, "outputs/stage2_movie/"))
        assert os.path.dirname(s["adapter"]) == os.path.dirname(s["training_report"]) == os.path.dirname(s["training_tokenizer"])
        adapters.add(s["adapter"])
    assert len(adapters) == 5
    assert student_info(cfg, "llama31_70b_student")["adapter"].endswith("llama31_70b_instruct_llama31_8b_lora_seed0/adapter_final")
    assert cfg["output_dir"] == "outputs/stage2_movie/eval_official1000_6cond_seed0"


def test_frozen_protocol_values(cfg):
    from interactive_environment import NO_PREFERENCE_EPS, PROTOCOL, QUESTION_BUDGET, USER_MODEL
    d = cfg["decoding"]
    assert d["do_sample"] is False and d["num_beams"] == 1 and d["batch_size"] == 1 and d["seed"] == 0
    assert d["question_max_new_tokens"] == 48 and d["final_max_new_tokens"] == 32
    assert d["dtype"] == "bfloat16" and d["attn_implementation"] == "sdpa" and d["pad_token"] == "<|finetune_right_pad_id|>"
    assert QUESTION_BUDGET == cfg["question_budget"] == PROTOCOL["question_budget"] == 10
    assert cfg["user_model"] == USER_MODEL == "deterministic" and cfg["no_preference_eps"] == NO_PREFERENCE_EPS == 0.0
    assert cfg["smoke"]["rows_per_condition"] == 4
    assert cfg["bootstrap"] == {"enabled": True, "samples": 10000, "seed": 0}
    assert cfg["diagnostics"] == {"n_particles": 200000, "seed": 0, "tau": 0.1}
    assert PROTOCOL["invalid_question"]["feedback"] == "Invalid question." and PROTOCOL["invalid_question"]["consume_turn"]
    assert not PROTOCOL["invalid_question"]["repair"] and not PROTOCOL["repeated_valid_question"]["free_retry"]
    assert PROTOCOL["malformed_final_recommendation"]["success_at_10"] == 0


def test_slurm_script_shape_and_symlink():
    script = os.path.join(BUNDLE, "scripts", "stage2_movie_eval_6cond_official1000.sbatch")
    s = open(script).read()
    body = "\n".join(l for l in s.splitlines() if not l.lstrip().startswith("#"))
    for flag in ("--gres=gpu:6", "--partition=batch", "--account=YOUR_SLURM_ACCOUNT", "--time=10:00:00",
                 "--cpus-per-task=32", "--mem=256G", "--job-name=s2_movie_e_official1000_6cond", "--nodes=1"):
        assert flag in s, flag
    for c in EXPECTED:
        assert c in body, c
    assert "--mode smoke" in body and "--mode full" in body and "CUDA_VISIBLE_DEVICES=$k" in body
    assert "mtp_circuit_train" in body and "HF_HUB_OFFLINE=1" in body and "MTP_OFFLINE=1" in body
    assert "preflight_official1000.py" in body and "compare_multi_conditions.py" in body and "report_multi_evaluation.py" in body
    assert "sbatch " not in body
    assert body.index("--mode smoke") < body.index("--mode full") < body.index("compare_multi_conditions.py")
    link = "/path/to/REPO_ROOT/scripts/stage2_movie_eval_6cond_official1000.sbatch"
    assert os.path.islink(link) and os.path.realpath(link) == os.path.realpath(script)
