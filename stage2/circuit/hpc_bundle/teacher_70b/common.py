"""Shared constants/helpers for the strong-teacher (Llama-3.1-70B-Instruct) pipeline.

Everything under ``teacher_70b/`` imports from here so the schema version, the
teacher name and the path conventions live in exactly one place.  Frozen
Stage-2 helpers (hashing, JSONL IO, bank access, prompt template, parser) are
REUSED from the parent bundle, never duplicated.
"""

from __future__ import annotations

import datetime
import glob
import hashlib
import os
import subprocess
import sys
from typing import Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
EVAL_DIR = os.path.join(BUNDLE, "evaluation")
for p in (HERE, BUNDLE, EVAL_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("MTP_OFFLINE", "1")

TEACHER_NAME = "llama31_70b_instruct"
SCHEMA_VERSION = "circuit_70b_teacher_master_trace_v1"
SFT_COMPILER_VERSION = "compile_70b_sft_v1"
DEFAULT_CONFIG = os.path.join(HERE, "configs", "llama31_70b_instruct_teacher.yaml")
INVENTORIES = ["3/3/0", "3/3/1", "1/5/2"]

# fields that exist in a Master Trace for scoring only and must never reach a model-visible prompt
PRIVATE_FIELDS = ["theta_star", "circuits_hidden", "truth_tables_hidden", "gate_allocation_hidden"]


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
    return cfg


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def trace_file(cfg: dict, split: str) -> str:
    return os.path.join(resolve(cfg["traces_dir"]), split, f"{cfg['teacher_name']}.jsonl")


def parts_dir(cfg: dict, split: str) -> str:
    return os.path.join(resolve(cfg["traces_dir"]), "parts", split)


def reports_dir(cfg: dict) -> str:
    return os.path.join(resolve(cfg["traces_dir"]), "reports")


def sft_file(cfg: dict, split: str) -> str:
    return os.path.join(resolve(cfg["sft_dir"]), cfg["teacher_name"], f"{split}.jsonl")


def reference_trace_file(cfg: dict, split: str) -> str:
    return os.path.join(resolve(cfg["reference_traces_dir"]), split, f"{cfg['reference_teacher']}.jsonl")


def reference_sft_file(cfg: dict, split: str) -> str:
    return os.path.join(resolve(cfg["reference_sft_dir"]), cfg["reference_teacher"], f"{split}.jsonl")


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


def hf_snapshot_dir(repo: str, revision: Optional[str] = None) -> Optional[str]:
    """Local snapshot directory of a cached HF checkpoint (None if not cached)."""
    root = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub",
                        "models--" + repo.replace("/", "--"), "snapshots")
    cands = [os.path.join(root, revision)] if revision else sorted(glob.glob(os.path.join(root, "*")))
    for s in cands:
        if os.path.exists(os.path.join(s, "config.json")) and glob.glob(os.path.join(s, "*.safetensors")):
            return s
    return None


def inventory_label(inv) -> str:
    return f"{inv[0]}/{inv[1]}/{inv[2]}"


def components_of(raw_ep: dict) -> Dict[str, int]:
    return {k: int(raw_ep["components"].get(k, 0)) for k in ("AND", "OR", "NOT")}


def git_state(root: str = BUNDLE) -> dict:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL).decode().strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=root, stderr=subprocess.DEVNULL).decode().strip()
        return {"git_commit": commit, "git_dirty": bool(dirty)}
    except Exception:
        return {"git_commit": None, "git_dirty": None, "note": "not a git repository"}
