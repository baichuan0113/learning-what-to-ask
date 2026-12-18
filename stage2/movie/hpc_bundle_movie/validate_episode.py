"""Per-episode and per-bank validation (plan section 9.1-9.3).  Hard checks; a bank
with any violation is rejected.

    MTP_OFFLINE=1 python validate_episode.py --bank data/movie_recommendation/episode_bank_main
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from typing import Dict, List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from movie_task import (ATTRIBUTES, EPISODE_SCHEMA_VERSION, GRID, MIN_CREDIT, N_ATTR, N_SEEN, N_UNSEEN,  # noqa: E402
                        SEEN_DECIMALS, UNSEEN_DECIMALS, load_official_manifest, normalize_title,
                        official_exclusions, optimal_unseen, table_hash, theta_key, utilities)

SEEN_SUM_RANGE = (6.0, 9.2)
UNSEEN_SUM_RANGE = (7.0, 9.1)
SEEN_MIN_COUNT_RANGE = (3, 5)
SPLITS = ["train", "val", "synthetic_test"]


def _is_decimal(v: float, d: int) -> bool:
    return abs(float(v) * 10 ** d - round(float(v) * 10 ** d)) < 1e-6


def validate_episode(ep: dict, exclusions: dict) -> List[str]:
    """Return the list of violated rules (empty = valid)."""
    bad: List[str] = []
    if ep.get("schema_version") != EPISODE_SCHEMA_VERSION:
        bad.append("schema_version")
    for k in ("episode_id", "bank_name", "split", "set_id", "user_id", "movie_attributes", "seen_movies_names",
              "seen_movies_attribute_scores", "unseen_movies_names", "unseen_movies_attribute_scores",
              "user_preference_function", "theta_star", "theta_key", "table_hash", "u_seen", "u_unseen",
              "best_unseen_idx", "best_unseen_utility"):
        if k not in ep:
            bad.append(f"missing {k}")
    if bad:
        return bad
    if list(ep["movie_attributes"]) != ATTRIBUTES:
        bad.append("attribute names != official")
    seen, unseen = ep["seen_movies_attribute_scores"], ep["unseen_movies_attribute_scores"]
    if len(ep["seen_movies_names"]) != N_SEEN or len(seen) != N_SEEN:
        bad.append("seen count != 20")
    if len(ep["unseen_movies_names"]) != N_UNSEEN or len(unseen) != N_UNSEEN:
        bad.append("unseen count != 40")
    if any(len(r) != N_ATTR for r in seen + unseen):
        bad.append("score row length != 8")
    for r in seen:
        if any(not _is_decimal(v, SEEN_DECIMALS) for v in r):
            bad.append("seen score not 1-decimal"); break
        if any(v < MIN_CREDIT - 1e-9 for v in r):
            bad.append("seen score < min credit"); break
        c = sum(1 for v in r if abs(v - MIN_CREDIT) < 1e-9)
        if not (SEEN_MIN_COUNT_RANGE[0] <= c <= SEEN_MIN_COUNT_RANGE[1]):
            bad.append(f"seen min-credit count {c} outside {SEEN_MIN_COUNT_RANGE}"); break
        if not (SEEN_SUM_RANGE[0] <= sum(r) <= SEEN_SUM_RANGE[1]):
            bad.append("seen sum outside range"); break
    for r in unseen:
        if any(not _is_decimal(v, UNSEEN_DECIMALS) for v in r):
            bad.append("unseen score not 2-decimal"); break
        if any(v < MIN_CREDIT - 1e-9 for v in r):
            bad.append("unseen score < min credit"); break
        if not (UNSEEN_SUM_RANGE[0] <= sum(r) <= UNSEEN_SUM_RANGE[1]):
            bad.append("unseen sum outside range"); break
    titles = [normalize_title(t) for t in ep["seen_movies_names"] + ep["unseen_movies_names"]]
    if len(set(titles)) != N_SEEN + N_UNSEEN:
        bad.append("duplicate title within episode")
    if any(t != raw for t, raw in zip(titles, ep["seen_movies_names"] + ep["unseen_movies_names"])):
        bad.append("title not whitespace-normalised")
    if any(t in exclusions["titles"] for t in titles):
        bad.append("official title used")
    theta = ep["theta_star"]
    try:
        k = theta_key(theta)
        if k != ep["theta_key"] or ep["user_preference_function"] != theta:
            bad.append("theta_key/user_preference_function inconsistent")
        if k in exclusions["theta_keys"]:
            bad.append("theta_star is an official theta")
    except ValueError:
        bad.append("theta not on grid")
    if not any("decimal" in b or "length" in b for b in bad):
        th = table_hash(seen, unseen)
        if th != ep["table_hash"]:
            bad.append("table_hash inconsistent")
        if th in exclusions["table_hashes"]:
            bad.append("score table is an official table")
    if not bad:
        u_s, u_u = utilities(theta, seen), utilities(theta, unseen)
        if np.max(np.abs(u_s - np.asarray(ep["u_seen"]))) > 1e-9 or np.max(np.abs(u_u - np.asarray(ep["u_unseen"]))) > 1e-9:
            bad.append("utilities not reproducible")
        best, umax = optimal_unseen(u_u)
        if best != ep["best_unseen_idx"] or abs(umax - ep["best_unseen_utility"]) > 1e-9:
            bad.append("best_unseen not reproducible")
    return bad


def validate_bank(bank_dir: str, exclusions: dict) -> dict:
    res: Dict[str, object] = {"bank_dir": os.path.abspath(bank_dir), "splits": {}, "failures": []}
    theta_by_split, sets_by_split, tables = {}, {}, {}
    with open(os.path.join(bank_dir, "bank_manifest.json")) as f:
        manifest = json.load(f)
    for split in SPLITS:
        p = os.path.join(bank_dir, f"{split}.jsonl")
        with open(p) as f:
            eps = [json.loads(l) for l in f if l.strip()]
        n_bad = Counter()
        for ep in eps:
            for b in validate_episode(ep, exclusions):
                n_bad[b] += 1
            if ep["split"] != split:
                n_bad["split label"] += 1
        ids = [e["episode_id"] for e in eps]
        if len(set(ids)) != len(ids):
            n_bad["duplicate episode_id"] += 1
        theta_by_split[split] = [e["theta_key"] for e in eps]
        sets_by_split[split] = {e["set_id"] for e in eps}
        for e in eps:
            tables.setdefault(e["table_hash"], set()).add(e["set_id"])
        res["splits"][split] = {"rows": len(eps), "sets": len(sets_by_split[split]), "violations": dict(n_bad)}
        if manifest["splits"][split]["rows"] != len(eps):
            n_bad["row count != manifest"] += 1
        for k, v in n_bad.items():
            res["failures"].append(f"{split}: {k} x{v}")
    all_theta = [k for s in SPLITS for k in theta_by_split[s]]
    if len(set(all_theta)) != len(all_theta):
        res["failures"].append("theta_star repeated within the bank")
    if any(len(v) > 1 for v in tables.values()):
        res["failures"].append("score table shared by several sets")
    for a in SPLITS:
        for b in SPLITS:
            if a < b and sets_by_split[a] & sets_by_split[b]:
                res["failures"].append(f"set ids shared between {a} and {b}")
    res["status"] = "PASS" if not res["failures"] else "FAIL"
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--official", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    exc = official_exclusions(load_official_manifest(args.official))
    res = validate_bank(args.bank, exc)
    out = args.out or os.path.join(args.bank, "validation.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"bank validation: {res['status']} -> {out}")
    for fl in res["failures"]:
        print("  FAIL", fl)
    return 0 if res["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
