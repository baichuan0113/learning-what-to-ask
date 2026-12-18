"""Stage-2 Movie Recommendation: task constants, official-manifest access and the
canonical evaluation (plan sections 1, 5, 7, 8).  Mirrors the role of
circuit_hypotheses.py / circuit_validation.py helpers in the circuit bundle.

Everything numeric here is in the RAW attribute space of the benchmark
(utility = theta . scores).  The Stage-1 teachers work in the standardised
space built by ``episode_from_row`` (identical to mtp_validation.load_all_episodes).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

ATTRIBUTES = ["Intellectual Depth", "Pace", "Dialogue Focus", "Visual Details",
              "Soundtrack Presence", "Character Complexity", "Realism Level", "Emotional Intensity"]
N_ATTR = 8
N_SEEN = 20
N_UNSEEN = 40
GRID = [round(k / 10.0, 1) for k in range(10)]            # {0.0, ..., 0.9}
QUESTION_BUDGET = 10                                       # paper: 10 interactions + 1 final pick
MIN_CREDIT = 0.6
SEEN_DECIMALS = 1
UNSEEN_DECIMALS = 2
ALL_PAIRS = list(itertools.combinations(range(N_SEEN), 2))  # == run_experiment.ALL_PAIRS (190)
N_PAIRS = len(ALL_PAIRS)
ANSWERS = ("Yes", "No", "No Preference")
INVALID_FEEDBACK = "Invalid question."
PUBLIC_FIELDS = ["movie_attributes", "seen_movies_names", "seen_movies_attribute_scores",
                 "unseen_movies_names", "unseen_movies_attribute_scores"]
EPISODE_SCHEMA_VERSION = "movie_episode_v1"
DEFAULT_OFFICIAL = os.path.join(HERE, "data", "movie_recommendation", "official_test_manifest.json")
EPS = 1e-9
UTILITY_DECIMALS = 9      # theta has 1 decimal, scores <= 2 decimals -> exact utilities are multiples of 1e-3; rounding the
                          # float64 dot product to 9 decimals makes mathematically equal utilities bitwise equal (float64
                          # noise is ~1e-15) without merging distinct ones (>= 1e-3 apart).  Without it exact ties -- 7/1000
                          # official optima, 1134/190000 official seen pairs -- were broken by one ulp (Job M-A 523492).


# ---------------------------------------------------------------------------
# hashing / formatting
# ---------------------------------------------------------------------------
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def fmt_score(v: float, decimals: int) -> str:
    """Canonical text of a score; asserts the text round-trips to the stored float."""
    s = f"{float(v):.{decimals}f}"
    if abs(float(s) - float(v)) > 1e-9:
        raise ValueError(f"score {v!r} is not a {decimals}-decimal value")
    return s


def theta_key(theta: Sequence[float]) -> str:
    vals = [float(v) for v in theta]
    if len(vals) != N_ATTR or any(abs(v - round(v, 1)) > 1e-9 or not (0.0 <= v <= 0.9) for v in vals):
        raise ValueError(f"theta not on the 1-decimal grid [0, 0.9]: {theta}")
    return ",".join(f"{v:.1f}" for v in vals)


def table_hash(seen_scores: Sequence[Sequence[float]], unseen_scores: Sequence[Sequence[float]]) -> str:
    """Order-independent hash of a (seen, unseen) score table (titles excluded)."""
    seen = sorted(",".join(fmt_score(v, SEEN_DECIMALS) for v in row) for row in seen_scores)
    unseen = sorted(",".join(fmt_score(v, UNSEEN_DECIMALS) for v in row) for row in unseen_scores)
    return sha256_text("SEEN\n" + "\n".join(seen) + "\nUNSEEN\n" + "\n".join(unseen))


def normalize_title(s: str) -> str:
    return " ".join(str(s).split())


# ---------------------------------------------------------------------------
# official manifest
# ---------------------------------------------------------------------------
def load_official_manifest(path: Optional[str] = None, verify: bool = True) -> dict:
    path = path or os.environ.get("MTP_MOVIE_MANIFEST") or DEFAULT_OFFICIAL
    with open(path) as f:
        m = json.load(f)
    if verify:
        rec = sha256_text("\n".join(sorted(m["row_sha256"])))
        if rec != m["manifest_sha256"]:
            raise ValueError(f"official manifest sha256 mismatch: {rec} != {m['manifest_sha256']}")
        assert m["num_rows"] == len(m["rows"]) == 1000, m["num_rows"]
        assert m["columns"] == PUBLIC_FIELDS[1:3] + PUBLIC_FIELDS[3:5] + [PUBLIC_FIELDS[0]] or \
            set(m["columns"]) == set(PUBLIC_FIELDS) | {"user_preference_function"}, m["columns"]
    m["_path"] = os.path.abspath(path)
    m["_file_sha256"] = sha256_file(path)
    return m


def official_exclusions(manifest: dict) -> dict:
    """Exclusion sets for the synthetic bank (plan section 5)."""
    rows = manifest["rows"]
    theta_keys = {theta_key(r["user_preference_function"]) for r in rows}
    tables = {table_hash(r["seen_movies_attribute_scores"], r["unseen_movies_attribute_scores"]) for r in rows}
    titles = set()
    for r in rows:
        titles.update(normalize_title(t) for t in r["seen_movies_names"])
        titles.update(normalize_title(t) for t in r["unseen_movies_names"])
    return {"theta_keys": theta_keys, "table_hashes": tables, "titles": titles,
            "official_manifest_sha256": manifest["manifest_sha256"],
            "official_manifest_file_sha256": manifest["_file_sha256"],
            "official_manifest_path": manifest["_path"], "num_rows": manifest["num_rows"]}


def exclusions_summary(exc: dict) -> dict:
    return {"n_theta": len(exc["theta_keys"]), "n_tables": len(exc["table_hashes"]), "n_titles": len(exc["titles"]),
            "theta_set_sha256": sha256_text("\n".join(sorted(exc["theta_keys"]))),
            "table_set_sha256": sha256_text("\n".join(sorted(exc["table_hashes"]))),
            "title_set_sha256": sha256_text("\n".join(sorted(exc["titles"]))),
            "official_manifest_sha256": exc["official_manifest_sha256"],
            "official_manifest_file_sha256": exc["official_manifest_file_sha256"]}


# ---------------------------------------------------------------------------
# canonical evaluation (raw space)
# ---------------------------------------------------------------------------
def utilities(theta: Sequence[float], scores: Sequence[Sequence[float]]) -> np.ndarray:
    """Exact (tie-preserving) utilities theta . scores, rounded to UTILITY_DECIMALS -- see the constant's note.
    Every tie-aware quantity (answer_for_pair, optimal_unseen, score_recommendation) relies on this rounding."""
    return np.round(np.asarray(scores, dtype=np.float64) @ np.asarray(theta, dtype=np.float64), UTILITY_DECIMALS)


def answer_for_pair(u_i: float, u_j: float, eps: float = 0.0) -> str:
    """Paper protocol (D1): 'Yes' iff score(i) > score(j), 'No' iff <, 'No Preference' iff |diff| <= eps."""
    d = float(u_i) - float(u_j)
    if abs(d) <= eps:
        return "No Preference"
    return "Yes" if d > 0 else "No"


def optimal_unseen(u_unseen: np.ndarray):
    """(indices attaining the maximum utility, maximum)."""
    u = np.asarray(u_unseen, dtype=np.float64)
    umax = float(u.max())
    return [int(k) for k in np.flatnonzero(u == umax)], umax


def score_recommendation(u_unseen: np.ndarray, rec_idx: Optional[int]) -> Dict[str, float]:
    """Success@10 (tie-aware), Stage-1 top1 (first argmax), normalised rank / regret of ONE recommendation.
    ``rec_idx is None`` = no valid recommendation (final parse failure): success 0, rank/regret 1."""
    u = np.asarray(u_unseen, dtype=np.float64)
    best, umax = optimal_unseen(u)
    umin = float(u.min())
    spread = umax - umin + EPS                                   # Stage-1 formula (run_experiment.eval_scores)
    if rec_idx is None:
        return {"success": False, "top1_stage1": False, "rank": None, "norm_rank": 1.0,
                "norm_regret": 1.0, "u_rec": None, "u_max": umax, "n_optimal": len(best)}
    r = int(rec_idx)
    assert 0 <= r < len(u)
    u_rec = float(u[r])
    rank = 1 + int(np.sum(u > u_rec))                            # ties share the best rank
    return {"success": bool(u_rec == umax), "top1_stage1": bool(r == int(np.argmax(u))),
            "rank": rank, "norm_rank": (rank - 1) / (len(u) - 1),
            "norm_regret": float((umax - u_rec) / spread), "u_rec": u_rec, "u_max": umax, "n_optimal": len(best)}


# ---------------------------------------------------------------------------
# episodes
# ---------------------------------------------------------------------------
def public_view(row: dict) -> dict:
    """The whitelisted public part of an official row or bank episode (deep copy)."""
    return json.loads(json.dumps({k: row[k] for k in PUBLIC_FIELDS}))


def check_public_view(pub: dict) -> None:
    assert list(pub["movie_attributes"]) == ATTRIBUTES, pub["movie_attributes"]
    assert len(pub["seen_movies_names"]) == N_SEEN and len(pub["seen_movies_attribute_scores"]) == N_SEEN
    assert len(pub["unseen_movies_names"]) == N_UNSEEN and len(pub["unseen_movies_attribute_scores"]) == N_UNSEEN
    assert all(len(r) == N_ATTR for r in pub["seen_movies_attribute_scores"])
    assert all(len(r) == N_ATTR for r in pub["unseen_movies_attribute_scores"])
    titles = [normalize_title(t) for t in pub["seen_movies_names"] + pub["unseen_movies_names"]]
    assert len(set(titles)) == N_SEEN + N_UNSEEN, "titles must be distinct within an episode"


def episode_from_row(row: dict, row_idx: int = 0) -> dict:
    """Stage-1 episode dict (identical standardisation to mtp_validation.load_all_episodes:
    z-score every attribute over the row's pooled 60 movies; theta_eff = theta * col_std) plus the raw
    public/private fields used by the Stage-2 environment and traces."""
    import torch
    theta_l = [float(v) for v in row["user_preference_function"]]
    theta = torch.tensor(theta_l, dtype=torch.float)
    seen_raw = torch.tensor(row["seen_movies_attribute_scores"], dtype=torch.float)
    unseen_raw = torch.tensor(row["unseen_movies_attribute_scores"], dtype=torch.float)
    pool = torch.cat([seen_raw, unseen_raw], dim=0)
    m, s = pool.mean(0), pool.std(0).clamp_min(EPS)
    u_seen = utilities(theta_l, row["seen_movies_attribute_scores"])
    u_unseen = utilities(theta_l, row["unseen_movies_attribute_scores"])
    return {
        "row_idx": int(row_idx),
        "theta_eff": theta * s,
        "col_std": s,
        "seen": (seen_raw - m) / s,
        "unseen": (unseen_raw - m) / s,
        "u_true_unseen": unseen_raw @ theta,      # float32, Stage-1 metric path
        "u_true_seen": seen_raw @ theta,
        # Stage-2 additions (raw space, float64)
        "theta_star": theta_l,
        "u_seen": u_seen,
        "u_unseen": u_unseen,
        "public": public_view(row),
        "episode_id": row.get("episode_id", f"official_{row_idx:04d}"),
    }


def pair_index(i: int, j: int) -> int:
    """Index of the unordered pair {i, j} in ALL_PAIRS."""
    a, b = (i, j) if i < j else (j, i)
    return ALL_PAIRS.index((a, b))
