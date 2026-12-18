"""Shared constants/helpers for the Movie Recommendation strong-teacher (Llama-3.1-70B-Instruct) pipeline.

Everything under ``teacher_70b/`` imports from here so the teacher name, the schema
version and the path conventions live in exactly one place.  Frozen Stage-2 helpers
(hashing, JSONL IO, bank access, prompt template, parsers, environment, diagnostics)
are REUSED from the parent bundle (``hpc_bundle_movie/``), never duplicated or edited.
"""

from __future__ import annotations

import datetime
import glob
import hashlib
import os
import subprocess
import sys
from typing import List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("MTP_OFFLINE", "1")

from master_trace_schema import SCHEMA_VERSION as MASTER_TRACE_SCHEMA  # noqa: E402  (movie_master_trace_v1)

TEACHER_70B = "llama31_70b_instruct"
TEACHER_NAME = TEACHER_70B
TEACHER_DISPLAY_NAME = "Llama-3.1-70B-Instruct"
SCHEMA_VERSION = MASTER_TRACE_SCHEMA                      # 70B traces use the SAME record layout as the Bayesian traces
SFT_COMPILER_VERSION = "compile_70b_sft_v1"
DEFAULT_CONFIG = os.path.join(HERE, "configs", "llama31_70b_instruct_teacher.yaml")

# default path conventions (relative to hpc_bundle_movie/); the config may override every one of them
DATA_DIR = "data/movie_recommendation"
DEFAULT_TRACES_DIR = f"{DATA_DIR}/master_traces_70b"      # {smoke,parts,train,val,synthetic_test,reports}
DEFAULT_SFT_DIR = f"{DATA_DIR}/sft/movie_sft_70b_v1"       # <sft_dir>/llama31_70b_instruct/{train,val}.jsonl
DEFAULT_FROZEN_DIR = f"{DATA_DIR}/frozen"
DEFAULT_FROZEN_VERSION = "movie_70b_teacher_sft_v1"       # frozen/movie_70b_teacher_sft_v1_{manifest.json,sha256.txt}
DEFAULT_STUDENT_OUTPUT_DIR = "outputs/stage2_movie/llama31_70b_instruct_teacher_llama31_8b_lora_seed0"


def resolve(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(BUNDLE, path)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load_config(path: str = DEFAULT_CONFIG) -> dict:
    import yaml
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = os.path.abspath(path)
    cfg["_config_sha256"] = sha256_file(path)
    cfg.setdefault("teacher_name", TEACHER_70B)
    cfg.setdefault("traces_dir", DEFAULT_TRACES_DIR)
    cfg.setdefault("sft_dir", DEFAULT_SFT_DIR)
    cfg.setdefault("frozen_dir", DEFAULT_FROZEN_DIR)
    cfg.setdefault("frozen_version", DEFAULT_FROZEN_VERSION)
    cfg.setdefault("student_output_dir", DEFAULT_STUDENT_OUTPUT_DIR)
    cfg.setdefault("splits", ["train", "val", "synthetic_test"])
    cfg.setdefault("sft_splits", ["train", "val"])
    cfg.setdefault("question_budget", 10)
    cfg.setdefault("user_model", "deterministic")
    cfg.setdefault("no_preference_eps", 0.0)
    return cfg


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------------
def trace_file(cfg: dict, split: str) -> str:
    return os.path.join(resolve(cfg["traces_dir"]), split, f"{cfg['teacher_name']}.jsonl")


def parts_dir(cfg: dict, split: str) -> str:
    return os.path.join(resolve(cfg["traces_dir"]), "parts", split)


def reports_dir(cfg: dict) -> str:
    return os.path.join(resolve(cfg["traces_dir"]), "reports")


def smoke_dir(cfg: dict) -> str:
    return os.path.join(resolve(cfg["traces_dir"]), "smoke")


def smoke_trace_file(cfg: dict, split: str) -> str:
    return os.path.join(smoke_dir(cfg), split, f"{cfg['teacher_name']}.jsonl")


def sft_teacher_dir(cfg: dict) -> str:
    return os.path.join(resolve(cfg["sft_dir"]), cfg["teacher_name"])


def sft_file(cfg: dict, split: str) -> str:
    return os.path.join(sft_teacher_dir(cfg), f"{split}.jsonl")


def frozen_manifest_path(cfg: dict) -> str:
    return os.path.join(resolve(cfg["frozen_dir"]), f"{cfg['frozen_version']}_manifest.json")


def frozen_sha256_path(cfg: dict) -> str:
    return os.path.join(resolve(cfg["frozen_dir"]), f"{cfg['frozen_version']}_sha256.txt")


def reference_trace_file(cfg: dict, split: str, teacher: Optional[str] = None) -> str:
    return os.path.join(resolve(cfg["reference_traces_dir"]), split, f"{teacher or cfg['reference_teacher']}.jsonl")


def reference_sft_file(cfg: dict, split: str, teacher: Optional[str] = None) -> str:
    return os.path.join(resolve(cfg["reference_sft_dir"]), teacher or cfg["reference_teacher"], f"{split}.jsonl")


def student_output_dir(cfg: dict) -> str:
    return resolve(cfg["student_output_dir"])


# ---------------------------------------------------------------------------
# environment probes
# ---------------------------------------------------------------------------
def gpu_snapshot() -> List[dict]:
    """[{index, name, memory_used_mib, memory_total_mib}] from nvidia-smi ([] when unavailable)."""
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total",
                                       "--format=csv,noheader,nounits"], text=True, timeout=30)
    except Exception:
        return []
    rows = []
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 4:
            rows.append({"index": int(parts[0]), "name": parts[1], "memory_used_mib": float(parts[2]),
                         "memory_total_mib": float(parts[3])})
    return rows


def hf_hub_dir() -> str:
    return os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")


def hf_snapshot_dir(repo: str, revision: Optional[str] = None) -> Optional[str]:
    """Local snapshot directory of a cached HF checkpoint (None if not cached)."""
    root = os.path.join(hf_hub_dir(), "models--" + repo.replace("/", "--"), "snapshots")
    cands = [os.path.join(root, revision)] if revision else sorted(glob.glob(os.path.join(root, "*")))
    for s in cands:
        if os.path.exists(os.path.join(s, "config.json")) and glob.glob(os.path.join(s, "*.safetensors")):
            return s
    return None


def hf_snapshot_shards(snapshot: str) -> dict:
    """{'n_shards', 'missing', 'bytes'} from model.safetensors.index.json (or the single safetensors file)."""
    import json
    idx = os.path.join(snapshot, "model.safetensors.index.json")
    if os.path.exists(idx):
        with open(idx) as f:
            shards = sorted(set(json.load(f)["weight_map"].values()))
    else:
        shards = [os.path.basename(p) for p in glob.glob(os.path.join(snapshot, "*.safetensors"))]
    missing = [s for s in shards if not os.path.exists(os.path.join(snapshot, s))]
    size = sum(os.path.getsize(os.path.join(snapshot, s)) for s in shards if s not in missing)
    return {"n_shards": len(shards), "missing": missing, "bytes": size,
            "realpath": os.path.realpath(snapshot), "on_scratch": "scratch" in os.path.realpath(snapshot).lower()}


def package_version(name: str) -> Optional[str]:
    try:
        import importlib.metadata as im
        return im.version(name)
    except Exception:
        return None


def git_state(root: str = BUNDLE) -> dict:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL).decode().strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=root, stderr=subprocess.DEVNULL).decode().strip()
        return {"git_commit": commit, "git_dirty": bool(dirty)}
    except Exception:
        return {"git_commit": None, "git_dirty": None, "note": "not a git repository"}


def log(msg: str) -> None:
    import time
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
