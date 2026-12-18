"""Step 1 -- freeze the official MTP Circuit Decoding test split.

Loads all 300 rows of ``arianhosseini/mt_puzzles`` / ``circuit_decoding`` /
``test``, canonicalises every ``circuit_joint_lookup`` to one 24-bit string,
cross-checks it against the canonical evaluator applied to the published
symbolic circuits, and writes ``data/circuit_decoding/official_test_manifest.json``
with the exclusion set (truth tables + sha256 hashes) that every synthetic
generation run must load.  The 300 rows are evaluation-only.

    .venv/bin/python distilling_paper/stage2/circuit/official_test_manifest.py
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from circuit_evaluator import canonicalize_theta, evaluate_joint_truth_table  # noqa: E402

DATASET, SUBSET, SPLIT = "arianhosseini/mt_puzzles", "circuit_decoding", "test"
DATA_DIR = os.path.join(HERE, "data", "circuit_decoding")
MANIFEST_PATH = os.path.join(DATA_DIR, "official_test_manifest.json")


def sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def exclusion_set_hash(theta_stars) -> str:
    """Stable hash of the exclusion set (sorted canonical tables)."""
    return sha256("\n".join(sorted(theta_stars)))


def build_manifest() -> dict:
    from datasets import load_dataset
    ds = load_dataset(DATASET, SUBSET)[SPLIT]
    rows = []
    for i in range(len(ds)):
        r = ds[i]
        c = r["controller"]
        theta = canonicalize_theta(c["circuit_joint_lookup"])
        # ordering / evaluator cross-check: published circuits must reproduce the lookup
        assert evaluate_joint_truth_table(c["circuits"]) == theta, (i, r["key"])
        rows.append({
            "row_idx": i,
            "key": int(r["key"]),
            "num_circuits": int(c["num_circuits"]),
            "num_inputs": int(c["num_inputs"]),
            "components": {k: int(v) for k, v in c["components"].items()},
            "truth_table_length": int(c["truth_table_length"]),
            "avg_reveals": float(c["avg_reveals"]),
            "circuits": list(c["circuits"]),            # evaluation-side only
            "theta_star": theta,
            "theta_sha256": sha256(theta),
        })
    theta_stars = sorted({row["theta_star"] for row in rows})
    inv_counts = Counter(f"{row['components']['AND']}/{row['components']['OR']}/{row['components']['NOT']}"
                         for row in rows)
    return {
        "dataset": DATASET,
        "subset": SUBSET,
        "split": SPLIT,
        "num_rows": len(rows),
        "unique_theta_count": len(theta_stars),
        "inventory_counts": dict(sorted(inv_counts.items())),
        "theta_star_hashes": [sha256(t) for t in theta_stars],
        "theta_stars": theta_stars,
        "manifest_sha256": exclusion_set_hash(theta_stars),
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "rows": rows,
    }


def save_manifest(manifest: dict, path: str = MANIFEST_PATH) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(manifest, f, indent=1)
    return path


def load_manifest(path: str = MANIFEST_PATH) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing -- run official_test_manifest.py first")
    with open(path) as f:
        manifest = json.load(f)
    # integrity: the stored hash must match the stored exclusion set
    assert manifest["manifest_sha256"] == exclusion_set_hash(manifest["theta_stars"]), \
        "official_test_manifest.json is corrupted (hash mismatch)"
    assert manifest["unique_theta_count"] == len(set(manifest["theta_stars"]))
    return manifest


def official_theta_set(manifest: dict) -> frozenset:
    return frozenset(manifest["theta_stars"])


if __name__ == "__main__":
    m = build_manifest()
    path = save_manifest(m)
    print(f"frozen official test set -> {path}")
    print(f"  rows: {m['num_rows']}, unique theta*: {m['unique_theta_count']}, "
          f"inventories: {m['inventory_counts']}")
    print(f"  exclusion-set sha256: {m['manifest_sha256']}")
