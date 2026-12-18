"""Stage 3b paired, episode-clustered bootstrap for condition contrasts on the same examples (plan section 18)."""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np


def clustered_paired_bootstrap(diffs: Sequence[float], clusters: Sequence[str], n_boot: int = 10000, seed: int = 0) -> Dict[str, float]:
    """diffs[i] = metric(B) - metric(A) on example i; clusters[i] = its official episode.  Resample EPISODES with replacement;
    the statistic is the mean over the resampled examples.  Returns mean, percentile 95 % CI, two-sided bootstrap p (fraction of
    resamples on the other side of 0, doubled, min 1/n_boot)."""
    d = np.asarray(diffs, dtype=np.float64)
    keep = ~np.isnan(d)
    d, cl = d[keep], np.asarray(clusters, dtype=object)[keep]
    if len(d) == 0:
        return {"mean": float("nan"), "ci": [float("nan"), float("nan")], "p": float("nan"), "n_examples": 0, "n_clusters": 0}
    uniq, inv = np.unique(cl, return_inverse=True)
    sums = np.bincount(inv, weights=d, minlength=len(uniq))
    cnts = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(uniq), size=(n_boot, len(uniq)))
    means = sums[idx].sum(1) / cnts[idx].sum(1)
    m = float(d.mean())
    lo, hi = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    p = min(1.0, 2.0 * min(float(np.mean(means <= 0.0)), float(np.mean(means >= 0.0))))
    return {"mean": m, "ci": [lo, hi], "p": max(p, 1.0 / n_boot), "n_examples": int(len(d)), "n_clusters": int(len(uniq))}
