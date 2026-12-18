"""Job M-D training-setup tests (plan section 21, 'Before M-D'): CPU only, tokenizer + meta-device model,
temporary fixtures -- the frozen v1 data need not exist."""
import hashlib
import json
import os
import random

import pytest
import yaml

from conftest import (ALL_TEACHERS, ANCHOR, BAYES_TEACHERS, BUNDLE, CONFIG_DIR, SCRIPTS_DIR, TEACHER_70B, TRAINING,
                      make_temp_config, read_jsonl, synthetic_sft_record)

transformers = pytest.importorskip("transformers")
from assistant_masking import (ENVIRONMENT_ANSWERS, FINAL_TAG_PREFIX, IGNORE_INDEX, QUERY_TAG_PREFIX,  # noqa: E402
                               build_input_and_labels, check_mask, render, supervised_text)
from dataset import (EXPECTED_MESSAGES, PadCollator, SFT_SCHEMA, load_sft_rows, tokenize_rows,  # noqa: E402
                     titles_from_config_message, length_stats)
from post_train_checks import PREFIX_BEFORE_Q1, PREFIX_BEFORE_Q6, judge_question, judge_recommendation  # noqa: E402
from validate_training_setup import (ALLOWED_CONFIG_DIFF, ALLOWED_CONFIG_DIFF_70B, NOT_READY_TEXT, READY_TEXT,  # noqa: E402
                                     allowed_diff_for, config_diff, sbatch_name_for)
from validate_training_setup import main as preflight_main  # noqa: E402
from sft_format import (FEEDBACKS, build_messages, config_message, load_prompts, question_text,  # noqa: E402
                        recommend_text)
from movie_task import PUBLIC_FIELDS, normalize_title  # noqa: E402

# Llama-3.1-8B-Instruct tokenizer_config.json chat_template as cached on 2026-09-12 (identical to the circuit Job-D1 run)
CHAT_TEMPLATE_SHA256 = "e10ca381b1ccc5cf9db52e371f3b6651576caee0a630b452e2816b2d404d4b65"
LORA = {"r": 32, "alpha": 64, "dropout": 0.05, "bias": "none",
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}


def cfg_of(teacher):
    return yaml.safe_load(open(os.path.join(CONFIG_DIR, f"{teacher}_llama31_8b_lora_seed0.yaml")))


# ---------------------------------------------------------------------------
# configs
# ---------------------------------------------------------------------------
def test_anchor_recipe_values(anchor_cfg):
    c, tr = anchor_cfg, anchor_cfg["training"]
    assert c["teacher"] == "elbo_eig" and c["experiment_name"] == "movie_elbo_eig_llama31_8b_lora_seed0"
    assert c["model_name_or_path"] == "meta-llama/Llama-3.1-8B-Instruct" and c["local_files_only"] is True
    assert c["max_seq_length"] == 4096 and c["pad_token"] == "<|finetune_right_pad_id|>" and c["supervise_eot"] is True
    assert c["lora"] == LORA and c["gradient_checkpointing"] is True and c["dtype"] == "bfloat16"
    assert c["expected_train_rows"] == 3600 and c["expected_val_rows"] == 400 and c["expected_num_gpus"] == 2
    assert c["training_seed"] == 0 and c["data_seed"] == 0 and c["packing"] is False and c["inventory_rebalancing"] is False
    assert tr["num_train_epochs"] == 3 and tr["learning_rate"] == 2e-4 and tr["lr_scheduler_type"] == "cosine"
    assert tr["warmup_ratio"] == 0.03 and tr["weight_decay"] == 0.01 and tr["max_grad_norm"] == 1.0
    assert tr["per_device_train_batch_size"] * tr["gradient_accumulation_steps"] * c["expected_num_gpus"] == 16
    assert tr["bf16"] is True and tr["fp16"] is False and tr["eval_strategy"] == "epoch" and tr["save_strategy"] == "epoch"
    assert tr["load_best_model_at_end"] is True and tr["metric_for_best_model"] == "eval_loss" and tr["greater_is_better"] is False
    assert tr["dataloader_num_workers"] == 4
    assert c["post_training"] == {"smoke_val_rows": 8, "max_new_tokens_question": 48, "max_new_tokens_recommend": 32}
    assert c["frozen_manifest"] == "data/movie_recommendation/frozen/movie_pre_job_d_v1_manifest.json"
    assert c["frozen_sha256"] == "data/movie_recommendation/frozen/movie_pre_job_d_v1_sha256.txt"


def test_recipe_matches_circuit_d1_except_max_seq_length_and_names(anchor_cfg):
    circuit = "/path/to/REPO_ROOT/stage2/circuit/hpc_bundle/training/configs/elbo_eig_llama31_8b_lora_seed0.yaml"
    if not os.path.exists(circuit):
        pytest.skip("circuit bundle not present")
    d1 = yaml.safe_load(open(circuit))
    diff = config_diff(d1, anchor_cfg)
    assert diff == {"experiment_name", "train_file", "val_file", "frozen_manifest", "frozen_sha256", "expected_train_rows",
                    "expected_val_rows", "output_dir", "max_seq_length", "post_training"}, sorted(diff)
    assert d1["max_seq_length"] == 2048 and anchor_cfg["max_seq_length"] == 4096
    assert anchor_cfg["lora"] == d1["lora"] and anchor_cfg["training"] == d1["training"]
    assert anchor_cfg["post_training"]["smoke_val_rows"] == d1["post_training"]["smoke_val_rows"] == 8


@pytest.mark.parametrize("teacher", ALL_TEACHERS)
def test_config_differs_from_anchor_only_in_allowed_keys(anchor_cfg, teacher):
    c = cfg_of(teacher)
    diff = config_diff(anchor_cfg, c)
    assert diff <= allowed_diff_for(c), sorted(diff)
    assert c["teacher"] == teacher and c["experiment_name"] == f"movie_{teacher}_llama31_8b_lora_seed0"
    assert c["output_dir"] == f"outputs/stage2_movie/{teacher}_llama31_8b_lora_seed0"
    sft = "movie_sft_70b_v1" if teacher == TEACHER_70B else "movie_sft_v1"
    assert c["train_file"] == f"data/movie_recommendation/sft/{sft}/{teacher}/train.jsonl"
    assert c["val_file"] == f"data/movie_recommendation/sft/{sft}/{teacher}/val.jsonl"
    if teacher == TEACHER_70B:
        assert c["frozen_manifest"] == "data/movie_recommendation/frozen/movie_70b_teacher_sft_v1_manifest.json"
        assert c["frozen_sha256"] == "data/movie_recommendation/frozen/movie_70b_teacher_sft_v1_sha256.txt"
        assert allowed_diff_for(c) == ALLOWED_CONFIG_DIFF_70B == ALLOWED_CONFIG_DIFF | {"frozen_manifest", "frozen_sha256"}
    else:
        assert diff <= ALLOWED_CONFIG_DIFF and c["frozen_sha256"] == anchor_cfg["frozen_sha256"]
    other = [t for t in ALL_TEACHERS if t != teacher and t not in teacher]
    assert not any(o in c["train_file"] or o in c["val_file"] or o in c["output_dir"] for o in other)


def test_diff_rule_rejects_recipe_changes(anchor_cfg):
    c = json.loads(json.dumps(anchor_cfg))
    c["training"]["learning_rate"] = 1e-4
    assert not config_diff(anchor_cfg, c) <= ALLOWED_CONFIG_DIFF_70B
    c = json.loads(json.dumps(anchor_cfg))
    c["max_seq_length"] = 2048
    assert config_diff(anchor_cfg, c) == {"max_seq_length"} and not config_diff(anchor_cfg, c) <= ALLOWED_CONFIG_DIFF


@pytest.mark.parametrize("teacher", ALL_TEACHERS)
def test_config_text_has_no_benchmark_or_trace_paths(teacher):
    txt = open(os.path.join(CONFIG_DIR, f"{teacher}_llama31_8b_lora_seed0.yaml")).read()
    assert "official" not in txt and "synthetic_test" not in txt and "master_traces" not in txt


# ---------------------------------------------------------------------------
# chat template + masking
# ---------------------------------------------------------------------------
def test_llama31_chat_template_unchanged(tok):
    assert hashlib.sha256(tok.chat_template.encode()).hexdigest() == CHAT_TEMPLATE_SHA256
    assert tok.eos_token == "<|eot_id|>" and tok.pad_token == "<|finetune_right_pad_id|>"
    assert tok.pad_token_id == 128004 and tok.eos_token_id == 128009 and tok.pad_token_id != tok.eos_token_id
    r = render(tok, [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}, {"role": "assistant", "content": "A"}])
    assert r == ("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\n"
                 "Today Date: 26 Jul 2024\n\nS<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nU<|eot_id|>"
                 "<|start_header_id|>assistant<|end_header_id|>\n\nA<|eot_id|>")
    assert render(tok, [{"role": "user", "content": "U"}], add_generation_prompt=True).endswith(
        "<|start_header_id|>assistant<|end_header_id|>\n\n")


def test_masking_constants_match_sft_format():
    assert tuple(ENVIRONMENT_ANSWERS) == tuple(FEEDBACKS)
    assert question_text("A", "B").startswith(QUERY_TAG_PREFIX) and recommend_text("T").startswith(FINAL_TAG_PREFIX)
    assert SFT_SCHEMA == "movie_sft_v1" and EXPECTED_MESSAGES == 24


def test_assistant_mask_exact_on_movie_dialogue(tok, debug_episodes):
    rec = synthetic_sft_record(debug_episodes["train"][0], "train", "elbo_eig", 0, random.Random(1))
    msgs = rec["messages"]
    assert len(msgs) == 24 and [m["role"] for m in msgs] == ["system", "user"] + ["assistant", "user"] * 10 + ["user", "assistant"]
    f = build_input_and_labels(tok, msgs, supervise_eot=True)
    ids, labels = f["input_ids"], f["labels"]
    assert len(ids) == len(labels) == len(f["attention_mask"]) and all(a == 1 for a in f["attention_mask"])
    # supervised runs == tokenised assistant contents + <|eot_id|>, in order
    runs, cur = [], []
    for t, l in zip(ids, labels):
        if l != IGNORE_INDEX:
            assert l == t
            cur.append(t)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    expected = [tok(m["content"] + tok.eos_token, add_special_tokens=False)["input_ids"] for m in msgs if m["role"] == "assistant"]
    assert runs == expected and len(runs) == 11
    assert all(r[-1] == tok.eos_token_id for r in runs)
    n_sup = sum(len(r) for r in runs)
    assert sum(l == IGNORE_INDEX for l in labels) == len(labels) - n_sup
    # everything non-assistant is -100: system, config, 10 answers, last-turn prompt, every header
    assert all(seg[1] is False for seg in f["segments"] if seg[0] in ("system", "user"))
    assert sum(seg[1] for seg in f["segments"]) == 11
    assert all(check_mask(tok, msgs, f).values()), check_mask(tok, msgs, f)
    sup = supervised_text(tok, ids, labels)
    assert sup[0].startswith("<question>Would you prefer watching ") and sup[-1].startswith("<recommend>")
    assert [s[: -len(tok.eos_token)] for s in sup] == [m["content"] for m in msgs if m["role"] == "assistant"]
    # the first supervised token is the first token of "<question>", the header "\n\n" is not supervised
    first = labels.index(next(l for l in labels if l != IGNORE_INDEX))
    assert tok.decode(ids[first - 3:first]).endswith("<|end_header_id|>\n\n")
    # the whole rendered dialogue tokenises to exactly the same ids (asserted inside build_input_and_labels too)
    assert tok(render(tok, msgs), add_special_tokens=False)["input_ids"] == ids


def test_supervise_eot_false_unmasks_only_the_eot(tok, debug_episodes):
    rec = synthetic_sft_record(debug_episodes["val"][0], "val", "elbo_eig", 0, random.Random(2))
    f1 = build_input_and_labels(tok, rec["messages"], supervise_eot=True)
    f0 = build_input_and_labels(tok, rec["messages"], supervise_eot=False)
    assert f1["input_ids"] == f0["input_ids"]
    assert sum(l != IGNORE_INDEX for l in f1["labels"]) - sum(l != IGNORE_INDEX for l in f0["labels"]) == 11


# ---------------------------------------------------------------------------
# sequence length (an official-row-sized dialogue: 20 seen x 8, 40 unseen x 8, 10 turns)
# ---------------------------------------------------------------------------
def test_official_row_sized_dialogue_fits_4096(tok, debug_episodes, anchor_cfg):
    prompts = load_prompts()
    worst, typical = 0, 0
    rng = random.Random(3)
    for split, eps in debug_episodes.items():
        for k, ep in enumerate(eps):
            public = {q: ep[q] for q in PUBLIC_FIELDS}
            seen = sorted(range(20), key=lambda i: -len(ep["seen_movies_names"][i]))
            unseen_longest = max(range(40), key=lambda i: len(ep["unseen_movies_names"][i]))
            # worst case: the two longest seen titles in every question, the longest feedback, the longest unseen title
            inter = [[seen[0], seen[1], "No Preference"]] * 10
            n_worst = len(build_input_and_labels(tok, build_messages(prompts, public, inter, unseen_longest))["input_ids"])
            n_typ = len(build_input_and_labels(tok, synthetic_sft_record(ep, split, "elbo_eig", k, rng)["messages"])["input_ids"])
            worst, typical = max(worst, n_worst), max(typical, n_typ)
    print(f"\nlongest worst-case dialogue over {sum(len(v) for v in debug_episodes.values())} debug episodes: {worst} tokens; typical max {typical}")
    assert typical <= worst < anchor_cfg["max_seq_length"] == 4096
    assert worst > 2048, "the circuit max_seq_length would truncate these dialogues"


# ---------------------------------------------------------------------------
# dataset helpers
# ---------------------------------------------------------------------------
def test_loader_accepts_tiny_sft_and_rejects_wrong_schema(tiny_sft, tmp_path):
    rows = load_sft_rows(os.path.join(tiny_sft, "elbo_eig", "train.jsonl"))
    assert len(rows) == 3 and all(len(r["messages"]) == 24 and r["schema_version"] == "movie_sft_v1" for r in rows)
    bad = tmp_path / "bad.jsonl"
    r = dict(rows[0], schema_version="circuit_sft_v1")
    bad.write_text(json.dumps(r) + "\n")
    with pytest.raises(ValueError):
        load_sft_rows(str(bad))
    r = dict(rows[0], messages=rows[0]["messages"][:-1])
    bad.write_text(json.dumps(r) + "\n")
    with pytest.raises(ValueError):
        load_sft_rows(str(bad))


def test_titles_from_config_message_roundtrip(debug_episodes):
    ep = debug_episodes["train"][1]
    public = {q: ep[q] for q in PUBLIC_FIELDS}
    t = titles_from_config_message(config_message(public))
    assert t["seen"] == [normalize_title(x) for x in ep["seen_movies_names"]] and len(t["seen"]) == 20
    assert t["unseen"] == [normalize_title(x) for x in ep["unseen_movies_names"]] and len(t["unseen"]) == 40


def test_pad_collator_and_length_stats(tok, tiny_sft):
    rows = load_sft_rows(os.path.join(tiny_sft, "elbo_eig", "val.jsonl"))
    feats = tokenize_rows(tok, rows, show_progress=False)
    st = length_stats(feats)
    assert st["n"] == 2 and st["max"] >= st["min"] > 0 and st["supervised_tokens_total"] > 0
    feats[1]["input_ids"] = feats[1]["input_ids"][:-7]
    feats[1]["labels"] = feats[1]["labels"][:-7]
    feats[1]["attention_mask"] = feats[1]["attention_mask"][:-7]
    b = PadCollator(tok.pad_token_id)([{k: f[k] for k in ("input_ids", "labels", "attention_mask")} for f in feats])
    n = max(len(f["input_ids"]) for f in feats)
    assert b["input_ids"].shape == b["labels"].shape == b["attention_mask"].shape == (2, n)
    short = len(feats[1]["input_ids"])
    assert (b["input_ids"][1, short:] == tok.pad_token_id).all() and (b["labels"][1, short:] == IGNORE_INDEX).all()
    assert b["attention_mask"][1, :short].all() and not b["attention_mask"][1, short:].any()


# ---------------------------------------------------------------------------
# post-training judges (no model)
# ---------------------------------------------------------------------------
def test_smoke_prefixes_and_judges(debug_episodes):
    ep = debug_episodes["val"][1]
    rec = synthetic_sft_record(ep, "val", "elbo_eig", 1, random.Random(4))
    m = rec["messages"]
    assert PREFIX_BEFORE_Q1 == 2 and PREFIX_BEFORE_Q6 == 12
    assert m[PREFIX_BEFORE_Q1]["role"] == "assistant" and m[PREFIX_BEFORE_Q1 - 1]["role"] == "user"
    assert m[PREFIX_BEFORE_Q6]["role"] == "assistant" and sum(x["role"] == "assistant" for x in m[:PREFIX_BEFORE_Q6]) == 5
    assert m[-1]["role"] == "assistant" and m[-2]["content"] == load_prompts()["last_turn"]
    seen = [normalize_title(t) for t in ep["seen_movies_names"]]
    unseen = [normalize_title(t) for t in ep["unseen_movies_names"]]
    assert judge_question(question_text(seen[0], seen[1]), seen)["valid"]
    assert judge_question(m[2]["content"], seen)["valid"] and judge_question(m[12]["content"], seen)["valid"]
    assert not judge_question(question_text(seen[0], seen[0]), seen)["valid"]          # A == B
    assert not judge_question(question_text(seen[0], unseen[0]), seen)["valid"]        # unseen title
    assert not judge_question(f"Would you prefer watching {seen[0]} over {seen[1]}?", seen)["valid"]   # no tag
    assert not judge_question(question_text(seen[0], seen[1]) + " Because…", seen)["valid"]           # trailing text
    assert not judge_question("", seen)["valid"]
    assert judge_recommendation(recommend_text(unseen[3]), unseen) == {"valid": True, "title": unseen[3]}
    assert judge_recommendation(m[-1]["content"], unseen)["valid"]
    assert not judge_recommendation(recommend_text(seen[0]), unseen)["valid"]           # seen title
    assert not judge_recommendation(unseen[3], unseen)["valid"]                         # no tag
    assert not judge_recommendation("<recommend></recommend>", unseen)["valid"]


# ---------------------------------------------------------------------------
# preflight
# ---------------------------------------------------------------------------
def _run_preflight(tmp_path, cfg_path, anchor_path, name):
    rep = str(tmp_path / f"{name}.md")
    rc = preflight_main(["--config", cfg_path, "--anchor-config", anchor_path, "--report", rep])
    txt = open(rep).read()
    js = json.load(open(rep[:-3] + ".json"))
    return rc, txt, {c[0]: c[1] for c in js["checks"]}, js


def test_preflight_not_ready_when_frozen_file_missing(tmp_path, anchor_cfg, tiny_sft):
    cfg_path, _ = make_temp_config(tmp_path, anchor_cfg, tiny_sft, frozen=False)
    rc, txt, checks, _ = _run_preflight(tmp_path, cfg_path, cfg_path, "nofrozen")
    assert rc == 1 and txt.rstrip().endswith(f"**{NOT_READY_TEXT}**") and READY_TEXT not in txt
    assert checks["Frozen input hashes"] is False
    assert checks["Examples truncated"] is True and checks["LoRA target modules validated"] is True


def test_preflight_ready_with_temp_fixtures(tmp_path, anchor_cfg, tiny_sft):
    fz = tmp_path / "frozen"
    anchor_path, _ = make_temp_config(tmp_path / "anchor", anchor_cfg, tiny_sft, teacher="elbo_eig", frozen_dir=fz)
    cfg_path, _ = make_temp_config(tmp_path / "cond", anchor_cfg, tiny_sft, teacher="elbo_random", frozen_dir=fz)
    rc, txt, checks, js = _run_preflight(tmp_path, cfg_path, anchor_path, "ready")
    assert rc == 0 and txt.rstrip().endswith(f"**{READY_TEXT}**"), [k for k, v in checks.items() if not v]
    assert all(checks.values())
    assert js["info"]["train_len"]["max"] < 4096 and js["info"]["train_rows"] == 3 and js["info"]["val_rows"] == 2
    assert "Config differs from the ELBO+EIG anchor only in the allowed keys" in checks


def test_preflight_not_ready_on_recipe_drift_and_hash_mismatch(tmp_path, anchor_cfg, tiny_sft):
    fz = tmp_path / "frozen"
    anchor_path, _ = make_temp_config(tmp_path / "anchor", anchor_cfg, tiny_sft, teacher="elbo_eig", frozen_dir=fz)
    drift = json.loads(json.dumps(anchor_cfg["training"]))
    drift["per_device_train_batch_size"] = 1                    # global batch 8: both the diff and the batch check fail
    cfg_path, _ = make_temp_config(tmp_path / "drift", anchor_cfg, tiny_sft, teacher="elbo_random", training=drift, frozen_dir=fz)
    rc, txt, checks, _ = _run_preflight(tmp_path, cfg_path, anchor_path, "drift")
    assert rc == 1 and txt.rstrip().endswith(f"**{NOT_READY_TEXT}**")
    assert checks["Config differs from the ELBO+EIG anchor only in the allowed keys"] is False
    assert checks["Global batch = 16 dialogues/update"] is False
    assert checks["Frozen input hashes"] is True and checks["Frozen list covers train/val files"] is True
    # the allowed fallback (1 x 8) passes the batch check
    drift["gradient_accumulation_steps"] = 8
    cfg_path, _ = make_temp_config(tmp_path / "fallback", anchor_cfg, tiny_sft, teacher="elbo_random", training=drift)
    rc, txt, checks, _ = _run_preflight(tmp_path, cfg_path, cfg_path, "fallback")
    assert checks["Global batch = 16 dialogues/update"] is True and rc == 0
    # a tampered frozen dataset is caught
    cfg_path, cfg = make_temp_config(tmp_path / "tamper", anchor_cfg, tiny_sft, teacher="elbo_eig")
    with open(cfg["frozen_sha256"]) as f:
        lines = f.readlines()
    with open(cfg["frozen_sha256"], "w") as f:
        f.write("0" * 64 + lines[0][64:])
        f.writelines(lines[1:])
    rc, txt, checks, _ = _run_preflight(tmp_path, cfg_path, cfg_path, "tamper")
    assert rc == 1 and checks["Frozen input hashes"] is False


def test_train_sft_verify_frozen_requires_coverage(tmp_path, anchor_cfg, tiny_sft):
    import train_sft
    cfg_path, cfg = make_temp_config(tmp_path, anchor_cfg, tiny_sft)
    info = train_sft.verify_frozen(cfg)
    assert info["frozen_files_verified"] == 4 and info["sft_schema"] == "movie_sft_v1"   # 2 teachers x train/val
    assert info["prompt_template_sha256"] == load_prompts()["template_sha256"]
    with open(cfg["frozen_sha256"]) as f:
        lines = f.readlines()
    with open(cfg["frozen_sha256"], "w") as f:
        f.writelines(l for l in lines if not l.rstrip().endswith("elbo_eig/val.jsonl"))   # val.jsonl no longer listed
    with pytest.raises(RuntimeError, match="not covered"):
        train_sft.verify_frozen(cfg)


# ---------------------------------------------------------------------------
# sbatch scripts
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("teacher", ALL_TEACHERS)
def test_sbatch_script_mirrors_circuit_and_never_evaluates(teacher):
    c = cfg_of(teacher)
    link = os.path.join(SCRIPTS_DIR, sbatch_name_for(c))
    assert os.path.islink(link), link
    target = os.path.realpath(link)
    assert target == os.path.join(BUNDLE, "scripts", f"stage2_movie_train_{teacher}_llama31_8b.sbatch") and os.path.exists(target)
    txt = open(target).read()
    for s in (f"#SBATCH --job-name=s2_movie_d_{teacher}", "#SBATCH --partition=batch", "#SBATCH --account=YOUR_SLURM_ACCOUNT",
              "#SBATCH --gres=gpu:2", "#SBATCH --cpus-per-task=16", "#SBATCH --mem=128G", "#SBATCH --time=08:00:00",
              "hpc_bundle_movie/logs/slurm_%x_%j.out", "hpc_bundle_movie/logs/slurm_%x_%j.err",
              "ENV=/path/to/conda/envs/mtp_circuit_train", "MTP_OFFLINE=1", "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1",
              "training/validate_training_setup.py", "torchrun --standalone --nproc_per_node=2 training/train_sft.py",
              "training/post_train_checks.py", "training/write_training_report.py", "adapter_final_sha256.txt",
              f"training/configs/{teacher}_llama31_8b_lora_seed0.yaml", c["frozen_sha256"], "set -euo pipefail"):
        assert s in txt, s
    for bad in ("official_test_manifest", "evaluate_official_movie", "official_rows", "official1000", "official_1000", "synthetic_test"):
        assert bad not in txt, bad
    assert "sbatch " not in txt.replace("#   sbatch", "").replace("# sbatch", "")   # never self-submits
    if teacher == TEACHER_70B:
        assert "movie_70b_teacher_sft_v1_sha256.txt" in txt and "movie_pre_job_d_v1_sha256.txt" in txt
    else:
        assert "70b" not in txt.lower()


def test_environment_txt_is_the_circuit_copy():
    src = "/path/to/REPO_ROOT/stage2/circuit/hpc_bundle/training/environment.txt"
    dst = os.path.join(TRAINING, "environment.txt")
    assert os.path.exists(dst)
    if os.path.exists(src):
        assert open(src, "rb").read() == open(dst, "rb").read()
    assert "mtp_circuit_train" in open(dst).read()
