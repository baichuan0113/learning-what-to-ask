"""Split the episode bank by theta*, never by row (plan section 8.1).

Every unique 24-bit theta* is assigned to exactly one of train / val /
synthetic_test, stratified by gate inventory so each split contains all three
inventories.  Episodes that share a theta* (different seeds / symbolic
programs) therefore always land in the same split.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Dict, List, Tuple

SPLITS = ["train", "val", "synthetic_test"]


def check_split_disjoint(splits: Dict[str, List[dict]]) -> Dict[str, int]:
    thetas = {s: {e["theta_star"] for e in eps} for s, eps in splits.items()}
    overlaps = {}
    names = list(splits)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlaps[f"{names[i]}/{names[j]}"] = len(thetas[names[i]] & thetas[names[j]])
    if any(overlaps.values()):
        raise RuntimeError(f"splits share theta* values: {overlaps}")
    return overlaps


def split_by_theta(episodes: List[dict], train_ratio: float = 0.8, val_ratio: float = 0.1,
                   test_ratio: float = 0.1, seed: int = 0) -> Tuple[Dict[str, List[dict]], Dict[str, str]]:
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-9
    by_inv: Dict[str, Dict[str, List[dict]]] = defaultdict(lambda: defaultdict(list))
    for e in episodes:
        c = e["components"]
        by_inv[f"{c['AND']}/{c['OR']}/{c['NOT']}"][e["theta_star"]].append(e)

    rng = random.Random(seed)
    assignment: Dict[str, str] = {}
    for inv in sorted(by_inv):
        thetas = sorted(by_inv[inv])
        rng.shuffle(thetas)
        n = len(thetas)
        n_val, n_test = int(round(n * val_ratio)), int(round(n * test_ratio))
        if n >= 3:                                  # every split gets at least one table
            n_val, n_test = max(n_val, 1), max(n_test, 1)
        for idx, th in enumerate(thetas):
            assignment[th] = ("val" if idx < n_val else
                              "synthetic_test" if idx < n_val + n_test else "train")

    splits: Dict[str, List[dict]] = {s: [] for s in SPLITS}
    for e in episodes:
        splits[assignment[e["theta_star"]]].append(e)
    check_split_disjoint(splits)
    return splits, assignment
