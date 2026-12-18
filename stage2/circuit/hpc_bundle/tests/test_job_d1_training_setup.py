"""Job D1 plan section 37: training-setup tests (tokenizer-only, CPU, no model weights)."""
import json
import os

import pytest
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
CFG_PATH = os.path.join(BUNDLE, "training", "configs", "elbo_eig_llama31_8b_lora_seed0.yaml")
SBATCH = "/path/to/REPO_ROOT/scripts/stage2_circuit_train_elbo_eig_llama31_8b.sbatch"
transformers = pytest.importorskip("transformers")
import sys  # noqa: E402
sys.path.insert(0, os.path.join(BUNDLE, "training"))
from assistant_masking import IGNORE_INDEX, build_input_and_labels, check_mask, supervised_text  # noqa: E402
from dataset import length_stats, load_sft_rows, sha256_file, tokenize_rows  # noqa: E402


@pytest.fixture(scope="module")
def cfg():
    return yaml.safe_load(open(CFG_PATH))


@pytest.fixture(scope="module")
def tok(cfg):
    try:
        t = transformers.AutoTokenizer.from_pretrained(cfg["model_name_or_path"], local_files_only=True)
    except Exception as e:
        pytest.skip(f"tokenizer not cached: {e}")
    t.pad_token = cfg["pad_token"]
    return t


@pytest.fixture(scope="module")
def rows(cfg):
    return {"train": load_sft_rows(os.path.join(BUNDLE, cfg["train_file"])),
            "val": load_sft_rows(os.path.join(BUNDLE, cfg["val_file"]))}


def test_elbo_eig_dataset_paths_exist(cfg):
    for k in ("train_file", "val_file", "frozen_manifest", "frozen_sha256"):
        assert os.path.exists(os.path.join(BUNDLE, cfg[k])), cfg[k]
    assert "/elbo_eig/" in cfg["train_file"] and "/elbo_eig/" in cfg["val_file"]


def test_frozen_hashes_pass(cfg):
    n = 0
    for line in open(os.path.join(BUNDLE, cfg["frozen_sha256"])):
        d, rel = line.strip().split("  ", 1)
        assert sha256_file(os.path.join(BUNDLE, rel)) == d, rel
        n += 1
    assert n == 43


def test_train_val_counts(cfg, rows):
    assert len(rows["train"]) == cfg["expected_train_rows"] == 3397
    assert len(rows["val"]) == cfg["expected_val_rows"] == 435


def test_no_sequence_truncation(cfg, tok, rows):
    ft = tokenize_rows(tok, rows["train"], show_progress=False)
    fv = tokenize_rows(tok, rows["val"], show_progress=False)
    st, sv = length_stats(ft), length_stats(fv)
    assert max(st["max"], sv["max"]) <= cfg["max_seq_length"]
    assert sum(len(f["input_ids"]) > cfg["max_seq_length"] for f in ft + fv) == 0


def _feats(tok, r, cfg):
    return build_input_and_labels(tok, r["messages"], cfg["supervise_eot"])


def test_assistant_only_masking(cfg, tok, rows):
    for r in rows["train"][:5] + rows["val"][:5]:
        f = _feats(tok, r, cfg)
        c = check_mask(tok, r["messages"], f)
        assert all(c.values()), c
        assert any(l != IGNORE_INDEX for l in f["labels"])
        for role, sup, n, text in f["segments"]:
            if role in ("system", "user"):
                assert not sup


def test_environment_answers_are_masked(cfg, tok, rows):
    r = rows["train"][0]
    f = _feats(tok, r, cfg)
    sup = supervised_text(tok, f["input_ids"], f["labels"])
    eos = tok.eos_token
    for s in sup:
        assert s[: -len(eos)] not in ("0", "1")
    # every user message (config, 18 answers, last-turn prompt) is fully masked
    user_segs = [seg for seg in f["segments"] if seg[0] == "user"]
    assert len(user_segs) == 20 and all(seg[1] is False for seg in user_segs)


def test_query_outputs_are_supervised(cfg, tok, rows):
    r = rows["train"][1]
    f = _feats(tok, r, cfg)
    sup = [s[: -len(tok.eos_token)] for s in supervised_text(tok, f["input_ids"], f["labels"])]
    queries = [m["content"] for m in r["messages"] if m["role"] == "assistant"][:-1]
    assert len(queries) == 18 and sup[:18] == queries
    assert all(q.startswith("<query>") for q in sup[:18])


def test_final_guess_is_supervised(cfg, tok, rows):
    r = rows["val"][0]
    f = _feats(tok, r, cfg)
    sup = supervised_text(tok, f["input_ids"], f["labels"])
    assert sup[-1] == r["messages"][-1]["content"] + tok.eos_token
    assert sup[-1].startswith("<guess>") and len(sup) == 19


def test_lora_target_modules_exist(cfg):
    import torch
    mcfg = transformers.AutoConfig.from_pretrained(cfg["model_name_or_path"], local_files_only=True)
    with torch.device("meta"):
        m = transformers.AutoModelForCausalLM.from_config(mcfg)
    names = {n.split(".")[-1] for n, _ in m.named_modules()}
    for t in cfg["lora"]["target_modules"]:
        assert t in names, t
        assert sum(1 for n, _ in m.named_modules() if n.endswith("." + t)) == mcfg.num_hidden_layers


def test_config_uses_elbo_eig_only(cfg):
    assert cfg["teacher"] == "elbo_eig"
    for k in ("train_file", "val_file"):
        assert "elbo_eig" in cfg[k] and "elbo_random" not in cfg[k] and "exact_bayes" not in cfg[k]


def test_inventory_rebalancing_is_false(cfg):
    assert cfg["inventory_rebalancing"] is False and cfg["packing"] is False


def test_seed_is_zero(cfg):
    assert cfg["training_seed"] == 0 and cfg["data_seed"] == 0


def test_official_test_path_not_in_training_config():
    txt = open(CFG_PATH).read()
    assert "official" not in txt and "synthetic_test" not in txt and "master_traces" not in txt


def test_job_script_does_not_run_official_evaluation():
    if not os.path.exists(SBATCH):
        pytest.skip("sbatch script not created yet")
    txt = open(SBATCH).read()
    assert "--gres=gpu:2" in txt and "torchrun" in txt
    for bad in ("official_test_manifest", "circuit_validation.py", "official_rows", "mt_puzzles"):
        assert bad not in txt
    assert "sbatch " not in txt.replace("#   sbatch", "").replace("# sbatch", "")   # never self-submits
