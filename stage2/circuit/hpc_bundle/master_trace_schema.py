"""Stage-2 Master Trace schema + shared helpers (plan sections 4, 12, 15, 16).

One JSONL record = one (episode x teacher x replicate) rollout of a Stage-1
teacher on a frozen Episode Bank row.  Everything downstream (QC, reports,
SFT compilation, freezing) imports the constants from here so there is one
documented schema version.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from typing import Dict, Iterable, List, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from circuit_validation import (BENCH_TURNS, TURNS, METRICS, STEP_METRICS,  # noqa: E402
                                action_name, solve_turns)
from circuit_hypotheses import N_ACTIONS  # noqa: E402

SCHEMA_VERSION = "circuit_master_trace_v1"

# Stage-2 data/report name  ->  Stage-1 executable model name (plan section 4)
TEACHER_MODEL_MAP: Dict[str, str] = {
    "elbo_eig": "elbo_eig",
    "elbo_random": "elbo_random",
    "exact_bayes_eig": "oracle",
}
TEACHERS: List[str] = list(TEACHER_MODEL_MAP)
TEACHER_DISPLAY = {"elbo_eig": "ELBO+EIG", "elbo_random": "ELBO+Random",
                   "exact_bayes_eig": "Exact Bayes+EIG"}

DIAGNOSTIC_TURNS = TURNS               # 24
BENCHMARK_QUERY_BUDGET = BENCH_TURNS   # 18
SFT_SPLITS = ["train", "val"]          # never synthetic_test, never official rows
ACTIVE_BANK_NAME = "episode_bank_main"
SEED_STRIDE = 10_000                   # rollout_seed = 10_000 * row_idx + replicate

PRIVATE_FIELDS = ["theta_star", "circuits_hidden", "truth_tables_hidden",
                  "gate_allocation_hidden", "ground_truth_final"]

BY_TURN_FIELDS = [f"{m}_by_turn" for m in METRICS]                 # len turns+1
BY_QUERY_FIELDS = {"agree": "oracle_agreement_by_query",
                   "regret_bits": "exact_eig_regret_bits_by_query",
                   "eig_chosen_bits": "exact_eig_chosen_bits_by_query"}   # len turns

REQUIRED_FIELDS = [
    "schema_version", "episode_id", "row_idx", "split", "bank_name", "bank_dir",
    "bank_manifest_hash", "bank_manifest_sha256_field", "teacher", "stage1_model_name",
    "replicate_id", "rollout_seed", "inventory", "components", "theta_star",
    "circuits_hidden", "diagnostic_turns", "benchmark_query_budget", "interactions",
    "action_names", "map_idx_by_turn", "map_table_by_turn", *BY_TURN_FIELDS,
    *BY_QUERY_FIELDS.values(), "elbo_by_query", "benchmark_interactions",
    "teacher_final_guess_at_18", "ground_truth_final", "success_at_18",
    "bit_accuracy_at_18", "stage1_stable_solve_turn_24", "wall_time_s",
]


# ---------------------------------------------------------------------------
# hashing / IO
# ---------------------------------------------------------------------------
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def read_jsonl(path: str) -> List[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def iter_jsonl(path: str) -> Iterable[dict]:
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl_atomic(path: str, records: Iterable[dict]) -> int:
    """Single-writer, atomic (tmp + rename) JSONL write; returns #records."""
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    n = 0
    fd, tmp = tempfile.mkstemp(prefix=os.path.basename(path) + ".", suffix=".tmp", dir=d)
    try:
        with os.fdopen(fd, "w") as f:
            for r in records:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
                n += 1
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return n


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=False)
        f.write("\n")


# ---------------------------------------------------------------------------
# Episode Bank access
# ---------------------------------------------------------------------------
def inventory_label(inv) -> str:
    return f"{inv[0]}/{inv[1]}/{inv[2]}"


def bank_info(bank_dir: str) -> dict:
    """Name + hashes of a frozen bank (recorded in every downstream report)."""
    mpath = os.path.join(bank_dir, "bank_manifest.json")
    with open(mpath) as f:
        m = json.load(f)
    return {
        "bank_dir": os.path.abspath(bank_dir),
        "bank_name": m["config"]["bank_name"],
        "bank_dirname": os.path.basename(os.path.abspath(bank_dir)),
        "bank_manifest_path": os.path.abspath(mpath),
        "bank_manifest_hash": sha256_file(mpath),                     # sha256 of the file
        "bank_manifest_sha256_field": m["config"].get("official_test_manifest_hash"),
        "num_episodes": m.get("num_episodes"),
        "num_unique_theta": m.get("num_unique_theta"),
    }


def load_raw_bank_split(bank_dir: str, split: str) -> List[dict]:
    """Raw bank rows in file order (row_idx = position, adapter convention)."""
    return read_jsonl(os.path.join(bank_dir, f"{split}.jsonl"))


def official_manifest_info(path: str) -> dict:
    with open(path) as f:
        m = json.load(f)
    return {"official_manifest_path": os.path.abspath(path),
            "official_manifest_file_sha256": sha256_file(path),
            "official_manifest_sha256_field": m["manifest_sha256"],
            "official_num_rows": m["num_rows"],
            "official_theta_set": frozenset(m["theta_stars"])}


# ---------------------------------------------------------------------------
# record construction (from a captured Stage-1 trajectory)
# ---------------------------------------------------------------------------
def build_trace_record(raw_ep: dict, row_idx: int, split: str, bank: dict,
                       teacher: str, replicate_id: int, rollout_seed: int,
                       traj: dict, wall_time_s: float) -> dict:
    turns = len(traj["interactions"])
    assert turns == DIAGNOSTIC_TURNS, turns
    assert len(traj["map_table"]) == turns + 1
    success = [bool(v) for v in traj["success"]]
    inv = [int(raw_ep["components"].get(k, 0)) for k in ("AND", "OR", "NOT")]
    rec = {
        "schema_version": SCHEMA_VERSION,
        "episode_id": raw_ep["episode_id"],
        "row_idx": int(row_idx),
        "split": split,
        "bank_name": bank["bank_name"],
        "bank_dir": bank["bank_dirname"],
        "bank_manifest_hash": bank["bank_manifest_hash"],
        "bank_manifest_sha256_field": bank["bank_manifest_sha256_field"],
        "teacher": teacher,
        "stage1_model_name": TEACHER_MODEL_MAP[teacher],
        "replicate_id": int(replicate_id),
        "rollout_seed": int(rollout_seed),
        "inventory": inv,
        "components": {k: int(raw_ep["components"].get(k, 0)) for k in ("AND", "OR", "NOT")},
        "theta_star": raw_ep["theta_star"],
        "circuits_hidden": list(raw_ep["circuits_hidden"]),
        "diagnostic_turns": DIAGNOSTIC_TURNS,
        "benchmark_query_budget": BENCHMARK_QUERY_BUDGET,
        "interactions": [[int(a), int(y)] for a, y in traj["interactions"]],
        "action_names": [action_name(int(a)) for a, _ in traj["interactions"]],
        "map_idx_by_turn": [int(i) for i in traj["map_idx"]],
        "map_table_by_turn": list(traj["map_table"]),
    }
    for m in METRICS:
        rec[f"{m}_by_turn"] = [float(v) for v in traj[m]]
    rec["success_by_turn"] = success
    for m, name in BY_QUERY_FIELDS.items():
        rec[name] = [float(v) for v in traj[m]]
    rec["elbo_by_query"] = [float(v) for v in traj["elbo"]]
    b = BENCHMARK_QUERY_BUDGET
    rec["benchmark_interactions"] = rec["interactions"][:b]
    rec["teacher_final_guess_at_18"] = traj["map_table"][b]
    rec["ground_truth_final"] = raw_ep["theta_star"]
    rec["success_at_18"] = success[b]
    rec["bit_accuracy_at_18"] = float(traj["bit_acc"][b])
    rec["stage1_stable_solve_turn_24"] = float(
        solve_turns(np.array([success], dtype=float), turns)[0])
    rec["wall_time_s"] = float(wall_time_s)
    return rec


def trace_path(traces_dir: str, split: str, teacher: str) -> str:
    return os.path.join(traces_dir, split, f"{teacher}.jsonl")


def split_bank_ids(bank_dir: str, split: str) -> Tuple[List[str], List[str]]:
    rows = load_raw_bank_split(bank_dir, split)
    return [r["episode_id"] for r in rows], [r["theta_star"] for r in rows]
