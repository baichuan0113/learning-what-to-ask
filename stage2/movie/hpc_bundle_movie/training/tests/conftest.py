"""CPU fixtures for the Job M-D training tests: tiny SFT sets built from episode_bank_debug rows with
sft_format.build_messages (no teacher rollouts, no frozen data), temporary frozen files, tokenizer."""

import glob
import json
import os
import random
import sys

import pytest
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.abspath(os.path.join(HERE, ".."))
BUNDLE = os.path.abspath(os.path.join(TRAINING, ".."))
for p in (TRAINING, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("MTP_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

DEBUG_BANK = os.path.join(BUNDLE, "data", "movie_recommendation", "episode_bank_debug")
CONFIG_DIR = os.path.join(TRAINING, "configs")
ANCHOR = os.path.join(CONFIG_DIR, "elbo_eig_llama31_8b_lora_seed0.yaml")
SCRIPTS_DIR = "/path/to/REPO_ROOT/scripts"
BAYES_TEACHERS = ["elbo_eig", "elbo_random", "elbo_unc", "particle_bayes_eig"]
TEACHER_70B = "llama31_70b_instruct"
ALL_TEACHERS = BAYES_TEACHERS + [TEACHER_70B]
SMALL_N = {"train": 3, "val": 2}


def read_jsonl(path, n=None):
    with open(path) as f:
        rows = [json.loads(l) for l in f if l.strip()]
    return rows if n is None else rows[:n]


def _sha(path):
    import hashlib
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def synthetic_sft_record(ep: dict, split: str, teacher: str, row_idx: int, rng: random.Random,
                         interactions=None, final_idx=None) -> dict:
    """One movie_sft_v1 record (same keys as compile_sft_dataset.compile_record) from a bank episode:
    10 random distinct seen pairs answered with the D1 rule, final = the ground-truth optimum unless given."""
    from movie_task import N_SEEN, PUBLIC_FIELDS, answer_for_pair, utilities
    from sft_format import COMPILER_VERSION, SFT_SCHEMA_VERSION, build_messages, load_prompts
    prompts = load_prompts()
    public = {k: ep[k] for k in PUBLIC_FIELDS}
    u_seen = ep.get("u_seen") or list(utilities(ep["user_preference_function"], ep["seen_movies_attribute_scores"]))
    if interactions is None:
        pairs = set()
        while len(pairs) < 10:
            i, j = rng.sample(range(N_SEEN), 2)
            if (min(i, j), max(i, j)) not in pairs:
                pairs.add((min(i, j), max(i, j)))
                pass
        interactions = [[i, j, answer_for_pair(u_seen[i], u_seen[j])] for i, j in sorted(pairs, key=lambda p: rng.random())]
    if final_idx is None:
        b = ep["best_unseen_idx"]
        final_idx = int(b[0] if isinstance(b, list) else b)
    msgs = build_messages(prompts, public, interactions, final_idx)
    return {"schema_version": SFT_SCHEMA_VERSION, "compiler_version": COMPILER_VERSION,
            "episode_id": ep["episode_id"], "row_idx": row_idx, "split": split, "teacher": teacher,
            "replicate_id": 0, "bank_name": ep.get("bank_name", "debug"), "bank_manifest_hash": "test-fixture",
            "prompt_template_sha256": prompts["template_sha256"], "question_budget": 10,
            "user_model": "deterministic", "final_target_source": "teacher_recommendation_at_10", "messages": msgs}


@pytest.fixture(scope="session")
def anchor_cfg():
    return yaml.safe_load(open(ANCHOR))


@pytest.fixture(scope="session")
def tok(anchor_cfg):
    transformers = pytest.importorskip("transformers")
    try:
        t = transformers.AutoTokenizer.from_pretrained(anchor_cfg["model_name_or_path"], local_files_only=True)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"tokenizer not cached: {e}")
    t.pad_token = anchor_cfg["pad_token"]
    return t


@pytest.fixture(scope="session")
def debug_episodes():
    if not os.path.isdir(DEBUG_BANK):
        pytest.skip("episode_bank_debug not present")
    return {s: read_jsonl(os.path.join(DEBUG_BANK, f"{s}.jsonl")) for s in ("train", "val", "synthetic_test")}


@pytest.fixture(scope="session")
def tiny_sft(tmp_path_factory, debug_episodes):
    """<tmp>/movie_sft_v1/<teacher>/{train,val}.jsonl for elbo_eig and elbo_random (3 / 2 rows)."""
    d = tmp_path_factory.mktemp("sft_tiny") / "movie_sft_v1"
    rng = random.Random(0)
    for teacher in ("elbo_eig", "elbo_random"):
        os.makedirs(d / teacher)
        for split, n in SMALL_N.items():
            with open(d / teacher / f"{split}.jsonl", "w") as f:
                for k, ep in enumerate(debug_episodes[split][:n]):
                    f.write(json.dumps(synthetic_sft_record(ep, split, teacher, k, rng)) + "\n")
    return str(d)


def make_temp_config(tmp_path, anchor_cfg, tiny_sft, teacher="elbo_eig", frozen=True, frozen_dir=None, **overrides):
    """A config identical to the anchor except absolute temp paths + row counts (+ overrides); writes
    matching temp frozen files (all tiny SFT files) into ``frozen_dir`` when ``frozen``.  Returns (config_path, config_dict)."""
    from sft_format import load_prompts
    cfg = json.loads(json.dumps(anchor_cfg))
    os.makedirs(tmp_path, exist_ok=True)
    tf, vf = os.path.join(tiny_sft, teacher, "train.jsonl"), os.path.join(tiny_sft, teacher, "val.jsonl")
    fdir = frozen_dir or (tmp_path / "frozen")          # share one frozen_dir between an anchor and a condition config
    os.makedirs(fdir, exist_ok=True)
    man, sha = str(fdir / "movie_pre_job_d_v1_manifest.json"), str(fdir / "movie_pre_job_d_v1_sha256.txt")
    cfg.update(experiment_name=f"movie_{teacher}_llama31_8b_lora_seed0", teacher=teacher, train_file=tf, val_file=vf,
               frozen_manifest=man, frozen_sha256=sha, expected_train_rows=SMALL_N["train"], expected_val_rows=SMALL_N["val"],
               output_dir=str(tmp_path / "out" / teacher))
    cfg.update(overrides)
    if frozen:
        with open(man, "w") as f:
            json.dump({"version": "v1", "prompt_template_sha256": load_prompts()["template_sha256"],
                       "master_trace_schema": "movie_master_trace_v1", "sft_schema": "movie_sft_v1"}, f)
        with open(sha, "w") as f:                          # every tiny file (both teachers), sorted like freeze_pre_job_d
            for p in sorted(glob.glob(os.path.join(tiny_sft, "*", "*.jsonl"))):
                f.write(f"{_sha(p)}  {p}\n")
    path = tmp_path / f"{teacher}_llama31_8b_lora_seed0.yaml"
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return str(path), cfg
