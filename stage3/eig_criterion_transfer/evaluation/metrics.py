"""Stage 3b per-example ranking metrics from the 8 candidate logits and the reference EIG vector (plan section 17)."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence

import numpy as np

EPS = 1e-12


def per_example_metrics(z: Sequence[float], eig: Sequence[float], tie_tol: float, teacher_soft: Sequence[float]) -> Dict[str, float]:
    z = np.asarray(z, dtype=np.float64)
    g = np.asarray(eig, dtype=np.float64)
    j = int(np.argmax(z))
    gmax, gmin = float(g.max()), float(g.min())
    opt = set(int(i) for i in np.flatnonzero(g >= gmax - tie_tol))
    top1 = float(j in opt)
    raw_regret = gmax - float(g[j])
    norm_regret = raw_regret / (gmax - gmin + EPS)
    rel = (g - gmin) / (gmax - gmin + EPS)
    order = np.argsort(-z, kind="stable")
    dcg = float(sum(rel[i] / math.log2(r + 2) for r, i in enumerate(order)))
    ideal = float(sum(v / math.log2(r + 2) for r, v in enumerate(sorted(rel, reverse=True))))
    ndcg = dcg / ideal if ideal > 0 else 1.0
    agree = tot = 0
    for a in range(len(g)):
        for b in range(a + 1, len(g)):
            if abs(g[a] - g[b]) > tie_tol:
                tot += 1
                agree += 0.5 if z[a] == z[b] else int(np.sign(z[a] - z[b]) == np.sign(g[a] - g[b]))   # tied logits (bf16) count half
    pairwise = agree / tot if tot else float("nan")
    logp = z - (np.log(np.sum(np.exp(z - z.max()))) + z.max())
    t = np.asarray(teacher_soft, dtype=np.float64)
    kl = float(np.sum(np.where(t > 0, t * (np.log(np.clip(t, 1e-12, None)) - logp), 0.0)))
    return {"chosen": j, "top1": top1, "raw_regret": raw_regret, "norm_regret": norm_regret, "ndcg": ndcg, "pairwise": pairwise, "kl": kl,
            "n_optimal": len(opt), "chance_top1": len(opt) / len(g)}


def aggregate(rows: List[dict], keys=("top1", "norm_regret", "ndcg", "pairwise", "raw_regret", "kl", "chance_top1")) -> Dict[str, float]:
    out = {"n": len(rows)}
    for k in keys:
        v = [r[k] for r in rows if r.get(k) is not None and not (isinstance(r[k], float) and math.isnan(r[k]))]
        out[k] = float(np.mean(v)) if v else float("nan")
    return out
