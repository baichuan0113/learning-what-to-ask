"""Shared constants, paths and helpers of the Stage-2 Word Guess bundle (plan revision 2, 2026-09-14).

The bundle is relocatable: every path is derived from BUNDLE (the directory containing this package).  The Stage-1
package (stage1_word_guess/) is imported by putting its directory on sys.path (its modules import each other by bare
name); nothing in it is modified.  The base model is resolved through ``base_model_ref``: the environment variable
MTP_BASE_MODEL (a local directory with the Llama-3.1-8B-Instruct checkpoint, or a Hugging Face id that is already in
the local cache) overrides the config value, so the same YAML files run on any cluster.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from typing import Iterable, List

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
STAGE1_DIR = os.path.join(BUNDLE, "stage1_word_guess")
for _p in (BUNDLE, STAGE1_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DATA_DIR = os.path.join(BUNDLE, "data")
STAGE2_DATA_DIR = os.path.join(DATA_DIR, "word_guess_stage2")
OFFICIAL_MANIFEST = os.path.join(DATA_DIR, "word_guess", "official_test_manifest.json")
WORD_POOL_DIR = os.path.join(DATA_DIR, "word_pool")
PROMPT_DIR = os.path.join(BUNDLE, "prompts")
INSTRUCTION_PATH = os.path.join(PROMPT_DIR, "word_guess_instruction.txt")
BANK_DIR = os.path.join(STAGE2_DATA_DIR, "episode_bank_main")
TRACES_DIR = os.path.join(STAGE2_DATA_DIR, "master_traces")
SFT_DIR = os.path.join(STAGE2_DATA_DIR, "sft", "word_sft_v1")
FROZEN_DIR = os.path.join(STAGE2_DATA_DIR, "frozen")
OUTPUTS_DIR = os.path.join(BUNDLE, "outputs", "stage2_word")
STAGE1_RESULTS_DIR = os.path.join(BUNDLE, "results", "word_guess")

VOCAB_SIZE = 40
WORD_LENGTH = 5
MAX_TURNS = 40
TEACHERS = ("elbo_eig", "elbo_random", "exact_eig")
TEACHER_DISPLAY = {"elbo_eig": "ELBO+EIG", "elbo_random": "ELBO+Random", "exact_eig": "Exact Bayes+EIG"}
SPLITS = ("train", "val", "synthetic_test")
DEFAULT_BASE_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
ELBO_SUPPORT_THRESHOLD = 1e-3            # plan D5: ELBO "candidates" = words with q >= 1e-3 (checked equal to the exact support)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_obj(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def write_json_atomic(path: str, obj, indent: int = 1) -> None:
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=os.path.basename(path) + ".", suffix=".tmp", dir=d)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, indent=indent)
            f.write("\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def write_text_atomic(path: str, text: str) -> None:
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=os.path.basename(path) + ".", suffix=".tmp", dir=d)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def copy_file_atomic(src: str, dst: str) -> None:
    with open(src, "rb") as f:
        data = f.read()
    d = os.path.dirname(os.path.abspath(dst))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=os.path.basename(dst) + ".", suffix=".tmp", dir=d)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, dst)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def read_jsonl(path: str) -> List[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path: str, rows: Iterable[dict]) -> None:
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    os.replace(tmp, path)


def resolve(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(BUNDLE, path)


def relpath(path: str) -> str:
    return os.path.relpath(os.path.abspath(path), BUNDLE)


def base_model_ref(config_value: str = DEFAULT_BASE_MODEL) -> str:
    """The model reference passed to from_pretrained: MTP_BASE_MODEL (local directory or cached HF id) if set."""
    env = os.environ.get("MTP_BASE_MODEL", "").strip()
    return env or config_value


def base_model_is_local_dir(ref: str) -> bool:
    return os.path.isdir(ref) and os.path.exists(os.path.join(ref, "config.json"))


def load_instruction(path: str = INSTRUCTION_PATH) -> str:
    """The official instruction text (trailing newline stripped; the file itself is byte-identical to the HF snapshot)."""
    with open(path, encoding="utf-8") as f:
        return f.read().rstrip("\n")


def prompt_info(path: str = INSTRUCTION_PATH) -> dict:
    text = load_instruction(path)
    return {"instruction_path": path, "instruction_file_sha256": sha256_file(path),
            "instruction_text_sha256": sha256_text(text), "template_sha256": sha256_text("word_guess_v1\n" + text),
            "text": text}


def episode_id(split: str, vocab_idx: int, secret_idx: int) -> str:
    return f"main_v{vocab_idx:03d}_s{secret_idx:02d}"
