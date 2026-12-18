"""Freeze the official MTP Movie Recommendation test split (Stage 2, Step 1 analogue).

Loads all 1,000 rows of ``arianhosseini/mt_puzzles`` / ``movie_recommendation``
/ ``test`` with every column (preference vector, seen/unseen movie names and
attribute scores, attribute names) and writes
``data/movie_recommendation/official_test_manifest.json`` with per-row hashes,
per-row preference-vector hashes (the hidden state theta*) and an overall
manifest hash.  ``mtp_validation.official_rows()`` reads this file whenever the
dataset is unreachable, so the Stage-1 harness runs offline on a cluster.

    .venv/bin/python distilling_paper/stage2/movie/official_test_manifest_movie.py
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os

DATASET, SUBSET, SPLIT = "arianhosseini/mt_puzzles", "movie_recommendation", "test"
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data", "movie_recommendation")
MANIFEST_PATH = os.path.join(DATA_DIR, "official_test_manifest.json")


def sha256(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def build_manifest() -> dict:
    from datasets import load_dataset
    ds = load_dataset(DATASET, SUBSET)[SPLIT]
    rows, row_hashes, theta_hashes = [], [], []
    for i in range(len(ds)):
        r = dict(ds[i])
        assert len(r["user_preference_function"]) == 8
        assert len(r["seen_movies_attribute_scores"]) == 20 and len(r["unseen_movies_attribute_scores"]) == 40
        r["row_idx"] = i
        rows.append(r)
        row_hashes.append(sha256({k: v for k, v in r.items() if k != "row_idx"}))
        theta_hashes.append(sha256(r["user_preference_function"]))
    return {
        "dataset": DATASET, "subset": SUBSET, "split": SPLIT,
        "num_rows": len(rows),
        "columns": ds.column_names,
        "unique_theta_count": len(set(theta_hashes)),
        "row_sha256": row_hashes,
        "theta_sha256": theta_hashes,
        "manifest_sha256": hashlib.sha256("\n".join(sorted(row_hashes)).encode()).hexdigest(),
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "rows": rows,
    }


def load_manifest(path: str = MANIFEST_PATH) -> dict:
    with open(path) as f:
        m = json.load(f)
    assert m["manifest_sha256"] == hashlib.sha256("\n".join(sorted(m["row_sha256"])).encode()).hexdigest(), \
        "movie official_test_manifest.json is corrupted (hash mismatch)"
    return m


if __name__ == "__main__":
    m = build_manifest()
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(MANIFEST_PATH, "w") as f:
        json.dump(m, f)
    print(f"frozen official movie test set -> {MANIFEST_PATH}")
    print(f"  rows: {m['num_rows']}, unique preference vectors: {m['unique_theta_count']}, "
          f"columns: {m['columns']}")
    print(f"  manifest sha256: {m['manifest_sha256']}")
