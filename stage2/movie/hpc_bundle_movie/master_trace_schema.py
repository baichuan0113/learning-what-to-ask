"""Stage-2 Movie Master Trace schema + shared helpers (plan section 12.2).

One JSONL record = one (episode x teacher x replicate) rollout of a Stage-1 teacher on a frozen
Episode Bank row under the Stage-2 environment.  Everything downstream (QC, reports, SFT
compilation, freezing) imports the constants from here.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from typing import Dict, Iterable, List

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from movie_task import (PUBLIC_FIELDS, QUESTION_BUDGET, load_official_manifest, normalize_title,  # noqa: E402
                        official_exclusions)

SCHEMA_VERSION = "movie_master_trace_v1"

# Stage-2 data/report name -> Stage-1 executable model name (mtp_validation.MODELS)
TEACHER_MODEL_MAP: Dict[str, str] = {
    "elbo_eig": "elbo_eig",
    "elbo_random": "elbo_random",
    "elbo_unc": "elbo_unc",
    "particle_bayes_eig": "oracle",
}
TEACHERS: List[str] = list(TEACHER_MODEL_MAP)
TEACHER_DISPLAY = {"elbo_eig": "ELBO+EIG", "elbo_random": "ELBO+Random", "elbo_unc": "ELBO+Uncertainty",
                   "particle_bayes_eig": "Particle-Bayes+EIG", "llama31_70b_instruct": "Llama-3.1-70B-Instruct"}
STAGE1_METRICS = ["top1", "ndcg5", "ndcg10", "rank_true_best", "spearman", "kendall", "regret", "cos", "pred_std"]

BUDGET = QUESTION_BUDGET                # 10 questions, then the recommendation
SFT_SPLITS = ["train", "val"]           # never synthetic_test, never official rows
ALL_SPLITS = ["train", "val", "synthetic_test"]
ACTIVE_BANK_NAME = "episode_bank_main"
SEED_STRIDE = 10_000                    # rollout_seed = 10_000 * row_idx + replicate (Stage-1 convention)

PRIVATE_FIELDS = ["theta_star", "user_preference_function", "theta_key", "u_seen", "u_unseen",
                  "best_unseen_idx", "best_unseen_utility", "pair_utilities", "theta_hat_by_turn",
                  "metrics_by_turn", "diagnostics"]
DIAG_FIELDS = ["ref_eig_chosen_nats_by_query", "ref_eig_max_nats_by_query", "ref_eig_regret_nats_by_query",
               "ref_eig_optimal_by_query", "ref_n_tied_optimal_by_query", "ref_p_best_by_turn", "ref_config"]

REQUIRED_FIELDS = [
    "schema_version", "episode_id", "row_idx", "split", "bank_name", "bank_dir", "bank_manifest_hash",
    "bank_manifest_sha256_field", "teacher", "stage1_model_name", "replicate_id", "rollout_seed", "set_id", "user_id",
    *PUBLIC_FIELDS, "theta_star", "best_unseen_idx", "best_unseen_utility", "question_budget", "user_model",
    "tau_user", "no_preference_eps", "interactions", "pair_utilities", "valid_by_query", "repeated_by_query",
    "teacher_recommendation_idx", "teacher_recommendation_title", "success_at_10", "top1_stage1_at_10",
    "rank_at_10", "norm_rank_at_10", "norm_regret_at_10", "metrics_by_turn", "theta_hat_by_turn", "rates",
    "teacher_config", "wall_time_s",
]


# ---------------------------------------------------------------------------
# hashing / IO (identical to the circuit bundle)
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
# Episode Bank / official manifest access
# ---------------------------------------------------------------------------
def bank_info(bank_dir: str) -> dict:
    mpath = os.path.join(bank_dir, "bank_manifest.json")
    with open(mpath) as f:
        m = json.load(f)
    return {"bank_dir": os.path.abspath(bank_dir), "bank_name": m["config"]["bank_name"],
            "bank_dirname": os.path.basename(os.path.abspath(bank_dir)), "bank_manifest_path": os.path.abspath(mpath),
            "bank_manifest_hash": sha256_file(mpath),
            "bank_manifest_sha256_field": m["config"].get("official_test_manifest_hash"),
            "num_episodes": m.get("num_episodes"), "num_unique_theta": m.get("num_unique_theta"),
            "splits": {s: v["rows"] for s, v in m["splits"].items()}}


def load_raw_bank_split(bank_dir: str, split: str) -> List[dict]:
    return read_jsonl(os.path.join(bank_dir, f"{split}.jsonl"))


def official_manifest_info(path: str | None = None) -> dict:
    m = load_official_manifest(path)
    exc = official_exclusions(m)
    return {"official_manifest_path": m["_path"], "official_manifest_file_sha256": m["_file_sha256"],
            "official_manifest_sha256_field": m["manifest_sha256"], "official_num_rows": m["num_rows"],
            "official_theta_set": frozenset(exc["theta_keys"]), "official_table_set": frozenset(exc["table_hashes"]),
            "official_title_set": frozenset(exc["titles"])}


def trace_path(traces_dir: str, split: str, teacher: str) -> str:
    return os.path.join(traces_dir, split, f"{teacher}.jsonl")


# ---------------------------------------------------------------------------
# record construction (from a teacher_adapter trajectory)
# ---------------------------------------------------------------------------
def build_trace_record(raw_ep: dict, row_idx: int, split: str, bank: dict, teacher: str, replicate_id: int,
                       rollout_seed: int, traj: dict, wall_time_s: float) -> dict:
    inter = traj["interactions"]
    assert len(inter) == BUDGET, len(inter)
    hist = traj["history"]
    final = traj["final"]
    rec = {
        "schema_version": SCHEMA_VERSION,
        "episode_id": raw_ep["episode_id"], "row_idx": int(row_idx), "split": split,
        "bank_name": bank["bank_name"], "bank_dir": bank["bank_dirname"],
        "bank_manifest_hash": bank["bank_manifest_hash"], "bank_manifest_sha256_field": bank["bank_manifest_sha256_field"],
        "teacher": teacher, "stage1_model_name": TEACHER_MODEL_MAP[teacher],
        "replicate_id": int(replicate_id), "rollout_seed": int(rollout_seed),
        "set_id": int(raw_ep["set_id"]), "user_id": int(raw_ep["user_id"]),
    }
    for k in PUBLIC_FIELDS:
        rec[k] = raw_ep[k]
    rec.update({
        "theta_star": raw_ep["theta_star"],
        "best_unseen_idx": raw_ep["best_unseen_idx"], "best_unseen_utility": raw_ep["best_unseen_utility"],
        "question_budget": BUDGET, "user_model": traj["user_model"], "tau_user": traj["tau_user"],
        "no_preference_eps": traj["no_preference_eps"],
        "interactions": [[int(i), int(j), a] for i, j, a in inter],
        "pair_utilities": [[h["u_i"], h["u_j"]] for h in hist],
        "valid_by_query": [bool(h["valid"]) for h in hist],
        "repeated_by_query": [bool(h["repeated"]) for h in hist],
        "teacher_recommendation_idx": final["rec_idx"],
        "teacher_recommendation_title": normalize_title(raw_ep["unseen_movies_names"][final["rec_idx"]]),
        "success_at_10": bool(final["success"]), "top1_stage1_at_10": bool(final["top1_stage1"]),
        "rank_at_10": final["rank"], "norm_rank_at_10": float(final["norm_rank"]),
        "norm_regret_at_10": float(final["norm_regret"]),
        "metrics_by_turn": {m: [float(v) for v in traj["metrics_by_turn"][m]] for m in STAGE1_METRICS},
        "theta_hat_by_turn": traj["theta_hat_by_turn"],
        "rates": traj["rates"], "teacher_config": traj["teacher_config"], "wall_time_s": float(wall_time_s),
    })
    if "diagnostics" in traj:
        rec["diagnostics"] = traj["diagnostics"]
    return rec
