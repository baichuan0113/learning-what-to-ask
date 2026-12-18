"""Benchmark the latent-preference inference engine on an EXTERNAL ground truth:
HuggingFace ``arianhosseini/mt_puzzles`` (config ``movie_recommendation``).

Implements test/EXPERIMENT.md:

* Each dataset row = one dialogue episode with a known linear utility
  u(d) = theta* . phi(d) over 8 interpretable attributes.
* The system queries the 20 SEEN movies (pairwise or choice-of-4 feedback)
  and is evaluated by ranking the held-out 40 UNSEEN movies.
* We bypass LMEmbedder and feed the native 8-dim attribute vectors directly
  as ``item_embeddings`` (a supported configuration -- dim is a parameter).
* Attribute columns are z-scored across the row's seen+unseen pool, so the
  N(0, I) prior is well matched; in standardized space the effective true
  preference is theta*_eff = theta* * col_std (ranking-equivalent affine map).

Policies
--------
active        EIG (BALD) query selection over pairs / candidate sets
random        uniform query selection (same feedback channels)
prior         no queries at all (floor)
mean_of_liked average phi of all chosen items so far          (on random's data)
logistic      logistic-regression MAP point estimate of theta (on random's data)

The two non-Bayesian baselines are estimators computed on the SAME feedback
stream as the random policy, so the comparison isolates the value of the
variational machinery, not the data.

Run:
    .venv/bin/python test/run_experiment.py --quick      # smoke test
    .venv/bin/python test/run_experiment.py              # full experiment
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from latent_pref import LatentPreferenceModel
from latent_pref.active import listwise_eig, pairwise_eig

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_JSON = os.path.join(HERE, "results.json")
EPS = 1e-9

METRICS = ["top1", "ndcg5", "ndcg10", "rank_true_best", "spearman",
           "kendall", "regret", "cos", "pred_std"]


# ---------------------------------------------------------------------------
# Dataset -> per-row episode tensors
# ---------------------------------------------------------------------------
def load_episodes(n_users: int, sample_seed: int = 0) -> List[dict]:
    from datasets import load_dataset
    ds = load_dataset("arianhosseini/mt_puzzles", "movie_recommendation")["test"]
    rng = np.random.RandomState(sample_seed)
    idxs = rng.choice(len(ds), size=n_users, replace=False)

    episodes = []
    for i in idxs:
        row = ds[int(i)]
        theta = torch.tensor(row["user_preference_function"], dtype=torch.float)
        seen_raw = torch.tensor(row["seen_movies_attribute_scores"], dtype=torch.float)
        unseen_raw = torch.tensor(row["unseen_movies_attribute_scores"], dtype=torch.float)

        # z-score each attribute column over the row's full movie pool; the same
        # affine map is applied to both pools so utility DIFFERENCES are exact:
        # theta* . (phi_a - phi_b) = theta*_eff . (phi_a_std - phi_b_std) * 1
        pool = torch.cat([seen_raw, unseen_raw], dim=0)
        m, s = pool.mean(0), pool.std(0).clamp_min(EPS)
        episodes.append({
            "row_idx": int(i),
            "theta_eff": theta * s,                      # truth in standardized space
            "seen": (seen_raw - m) / s,                  # (20, 8) query pool
            "unseen": (unseen_raw - m) / s,              # (40, 8) eval pool
            "u_true_unseen": unseen_raw @ theta,         # raw ground-truth utilities
            "u_true_seen": seen_raw @ theta,
        })
    return episodes


# ---------------------------------------------------------------------------
# Simulated user: answers from the model's own likelihoods with temperature tau.
# Optionally misspecified: utility gains a non-linear +0.5*max(phi_raw) term,
# which in standardized space we emulate by adding 0.5*max over the de-scored
# raw utilities -- we precompute per-item utilities, so any utility works.
# ---------------------------------------------------------------------------
class SimUser:
    def __init__(self, u_seen: torch.Tensor, temperature: float, seed: int):
        self.u = u_seen                       # (20,) utility of each seen movie
        self.tau = temperature
        self.g = torch.Generator().manual_seed(seed)

    def choose_pair(self, i: int, j: int) -> int:
        """Return the chosen INDEX (i or j) via sigmoid((u_i-u_j)/tau)."""
        p_i = torch.sigmoid((self.u[i] - self.u[j]) / self.tau)
        return i if torch.rand((), generator=self.g).item() < p_i.item() else j

    def choose_from(self, idxs: List[int]) -> int:
        """Return position within idxs via softmax(u/tau)."""
        logits = self.u[idxs] / self.tau
        probs = torch.softmax(logits, dim=-1)
        return int(torch.multinomial(probs, 1, generator=self.g).item())


# ---------------------------------------------------------------------------
# Metrics (all on the held-out unseen pool)
# ---------------------------------------------------------------------------
def ndcg_at_k(pred_order: np.ndarray, u_true: np.ndarray, k: int) -> float:
    rel = (u_true - u_true.min()) / (u_true.max() - u_true.min() + EPS)
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (rel[pred_order[:k]] * disc).sum()
    ideal = np.argsort(-u_true)
    idcg = (rel[ideal[:k]] * disc).sum()
    return float(dcg / (idcg + EPS))


def spearman_rho(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / (np.sqrt((ra ** 2).sum() * (rb ** 2).sum()) + EPS))


def kendall_tau(a: np.ndarray, b: np.ndarray) -> float:
    sa = np.sign(a[:, None] - a[None, :])
    sb = np.sign(b[:, None] - b[None, :])
    iu = np.triu_indices(len(a), k=1)
    return float((sa[iu] * sb[iu]).mean())


def eval_scores(pred_scores: np.ndarray, ep: dict,
                pred_std: float = 0.0, cos: float = 0.0) -> Dict[str, float]:
    u_true = ep["u_true_unseen"].numpy()
    order = np.argsort(-pred_scores)
    true_best = int(np.argmax(u_true))
    spread = u_true.max() - u_true.min() + EPS
    return {
        "top1": float(order[0] == true_best),
        "ndcg5": ndcg_at_k(order, u_true, 5),
        "ndcg10": ndcg_at_k(order, u_true, 10),
        "rank_true_best": float(np.where(order == true_best)[0][0]) + 1.0,
        "spearman": spearman_rho(pred_scores, u_true),
        "kendall": kendall_tau(pred_scores, u_true),
        "regret": float((u_true[true_best] - u_true[order[0]]) / spread),
        "cos": cos,
        "pred_std": pred_std,
    }


def model_metrics(model: LatentPreferenceModel, ep: dict) -> Dict[str, float]:
    mu, var = model.q.detach_params()
    unseen = ep["unseen"]
    pred = (unseen @ mu).numpy()
    cos = float(torch.nn.functional.cosine_similarity(mu, ep["theta_eff"], dim=0))
    pred_std = float(((unseen ** 2) @ var).clamp_min(0).sqrt().mean())
    return eval_scores(pred, ep, pred_std=pred_std, cos=cos)


# ---------------------------------------------------------------------------
# Non-Bayesian baselines, computed on an accumulated feedback log.
# Log entries: (chosen_idx, [rejected_idxs]) over the seen pool.
# ---------------------------------------------------------------------------
def mean_of_liked_scores(log: List[Tuple[int, List[int]]], ep: dict) -> np.ndarray:
    if not log:
        return np.zeros(len(ep["unseen"]))
    liked = torch.stack([ep["seen"][c] for c, _ in log]).mean(0)
    return (ep["unseen"] @ liked).numpy()


def logistic_map_scores(log: List[Tuple[int, List[int]]], ep: dict,
                        l2: float = 1.0, steps: int = 150, lr: float = 0.1) -> np.ndarray:
    """MAP fit of sum log sigmoid(theta.(phi_c - phi_r)) - l2/2 ||theta||^2.
    Listwise observations are expanded to chosen-beats-each-rejected pairs."""
    if not log:
        return np.zeros(len(ep["unseen"]))
    diffs = torch.stack([ep["seen"][c] - ep["seen"][r]
                         for c, rejs in log for r in rejs])      # (P, 8)
    theta = torch.zeros(ep["seen"].size(1), requires_grad=True)
    opt = torch.optim.Adam([theta], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = -torch.nn.functional.logsigmoid(diffs @ theta).sum() \
               + 0.5 * l2 * (theta ** 2).sum()
        loss.backward()
        opt.step()
    return (ep["unseen"] @ theta.detach()).numpy()


# ---------------------------------------------------------------------------
# Query selection
# ---------------------------------------------------------------------------
ALL_PAIRS = list(itertools.combinations(range(20), 2))


def select_query(policy: str, channels: List[str], model: LatentPreferenceModel,
                 ep: dict, rng: np.random.RandomState, eig_samples: int,
                 max_sets: int) -> Tuple[str, tuple]:
    """Return ("pair", (i, j)) or ("choice", idxs)."""
    if policy == "random":
        ch = channels[rng.randint(len(channels))]
        if ch == "pair":
            return "pair", ALL_PAIRS[rng.randint(len(ALL_PAIRS))]
        return "choice", tuple(rng.choice(20, size=4, replace=False).tolist())

    # active: argmax EIG across every candidate query in every allowed channel
    theta = model.q.rsample(eig_samples).detach()        # (S, 8), reused everywhere
    best = (-1.0, None, None)
    if "pair" in channels:
        for (i, j) in ALL_PAIRS:
            eig = float(pairwise_eig(theta, ep["seen"][i], ep["seen"][j]))
            if eig > best[0]:
                best = (eig, "pair", (i, j))
    if "choice" in channels:
        for _ in range(max_sets):
            idxs = tuple(rng.choice(20, size=4, replace=False).tolist())
            eig = float(listwise_eig(theta, ep["seen"][list(idxs)]))
            if eig > best[0]:
                best = (eig, "choice", idxs)
    return best[1], best[2]


# ---------------------------------------------------------------------------
# One dialogue episode
# ---------------------------------------------------------------------------
def run_dialogue(ep: dict, policy: str, seed: int, *, turns: int,
                 channels: List[str], tau: float, prior_var: float,
                 inner_steps: int, eig_samples: int, max_sets: int,
                 misspec: bool, track_baselines: bool):
    """Returns {metric: [T+1 floats]} for the policy, plus (if tracked)
    the same for mean_of_liked / logistic riding on this feedback stream."""
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)

    u_seen = ep["u_true_seen"].clone()
    if misspec:  # non-linear utility the model's likelihood does not know about
        u_seen = u_seen + 0.5 * ep["seen"].max(dim=1).values

    user = SimUser(u_seen, temperature=tau, seed=seed)
    model = LatentPreferenceModel(item_embeddings=ep["unseen"], dim=8,
                                  prior_var=prior_var)

    traj = {m: [] for m in METRICS}
    bl_traj = {"mean_of_liked": {m: [] for m in METRICS},
               "logistic": {m: [] for m in METRICS}} if track_baselines else None
    log: List[Tuple[int, List[int]]] = []

    def record():
        for m, v in model_metrics(model, ep).items():
            traj[m].append(v)
        if track_baselines:
            for name, fn in (("mean_of_liked", mean_of_liked_scores),
                             ("logistic", logistic_map_scores)):
                for m, v in eval_scores(fn(log, ep), ep).items():
                    bl_traj[name][m].append(v)

    record()  # t=0 prior
    for _ in range(turns):
        if policy == "prior":
            record()
            continue
        kind, q = select_query(policy, channels, model, ep, rng,
                               eig_samples, max_sets)
        if kind == "pair":
            i, j = q
            c = user.choose_pair(i, j)
            r = j if c == i else i
            model.observe_pairwise(ep["seen"][c], ep["seen"][r],
                                   steps=inner_steps, lr=5e-2)
            log.append((c, [r]))
        else:
            idxs = list(q)
            pos = user.choose_from(idxs)
            model.observe_choice(ep["seen"][idxs], pos,
                                 steps=inner_steps, lr=5e-2)
            log.append((idxs[pos], [x for k, x in enumerate(idxs) if k != pos]))
        record()
    return traj, bl_traj


# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------
def condition_specs(quick: bool) -> Dict[str, dict]:
    """name -> overrides + scale. Headline runs every policy; ablations
    run active/random at reduced scale."""
    base = dict(channels=["pair", "choice"], tau=0.1, prior_var=1.0,
                misspec=False)
    n_main, s_main = (3, 1) if quick else (150, 3)
    n_abl, s_abl = (2, 1) if quick else (60, 2)
    specs = {
        "headline": dict(base, n_users=n_main, seeds=s_main,
                         policies=["active", "random", "prior"]),
        "channel_pair": dict(base, channels=["pair"], n_users=n_abl,
                             seeds=s_abl, policies=["active", "random"]),
        "channel_choice": dict(base, channels=["choice"], n_users=n_abl,
                               seeds=s_abl, policies=["active", "random"]),
        "noise_tau0.05": dict(base, tau=0.05, n_users=n_abl, seeds=s_abl,
                              policies=["active", "random"]),
        "noise_tau0.3": dict(base, tau=0.3, n_users=n_abl, seeds=s_abl,
                             policies=["active", "random"]),
        "noise_tau1.0": dict(base, tau=1.0, n_users=n_abl, seeds=s_abl,
                             policies=["active", "random"]),
        "prior_var0.5": dict(base, prior_var=0.5, n_users=n_abl, seeds=s_abl,
                             policies=["active"]),
        "prior_var2.0": dict(base, prior_var=2.0, n_users=n_abl, seeds=s_abl,
                             policies=["active"]),
        "misspecified": dict(base, misspec=True, n_users=n_abl, seeds=s_abl,
                             policies=["active", "random"]),
    }
    return specs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny smoke run")
    ap.add_argument("--turns", type=int, default=12)
    ap.add_argument("--inner-steps", type=int, default=50)
    ap.add_argument("--eig-samples", type=int, default=64)
    ap.add_argument("--max-sets", type=int, default=200)
    ap.add_argument("--only", type=str, default=None,
                    help="comma-separated condition names to run")
    args = ap.parse_args()

    specs = condition_specs(args.quick)
    if args.only:
        keep = args.only.split(",")
        specs = {k: v for k, v in specs.items() if k in keep}

    max_users = max(s["n_users"] for s in specs.values())
    print(f"Loading dataset ({max_users} users) ...", flush=True)
    episodes = load_episodes(max_users, sample_seed=0)

    results = {} if not os.path.exists(OUT_JSON) else json.load(open(OUT_JSON))
    results.setdefault("config", {}).update(vars(args))

    for cname, spec in specs.items():
        t0 = time.time()
        cond = results.setdefault("conditions", {}).setdefault(cname, {
            "spec": {k: v for k, v in spec.items() if k != "policies"}})
        for policy in spec["policies"]:
            runs = {m: [] for m in METRICS}
            bl_runs = {b: {m: [] for m in METRICS}
                       for b in ("mean_of_liked", "logistic")}
            track_bl = (policy == "random" and cname == "headline")
            for u in range(spec["n_users"]):
                for s in range(spec["seeds"]):
                    traj, bl = run_dialogue(
                        episodes[u], policy, seed=10_000 * u + s,
                        turns=args.turns, channels=spec["channels"],
                        tau=spec["tau"], prior_var=spec["prior_var"],
                        inner_steps=args.inner_steps,
                        eig_samples=args.eig_samples, max_sets=args.max_sets,
                        misspec=spec["misspec"], track_baselines=track_bl)
                    for m in METRICS:
                        runs[m].append(traj[m])
                    if track_bl:
                        for b in bl_runs:
                            for m in METRICS:
                                bl_runs[b][m].append(bl[b][m])
            cond[policy] = runs
            if track_bl:
                cond["mean_of_liked"] = bl_runs["mean_of_liked"]
                cond["logistic"] = bl_runs["logistic"]
            n_runs = spec["n_users"] * spec["seeds"]
            final_ndcg = float(np.mean([r[-1] for r in runs["ndcg10"]]))
            print(f"  [{cname}] {policy:<14} {n_runs:>4} dialogues  "
                  f"final NDCG@10={final_ndcg:.3f}  "
                  f"({time.time() - t0:.0f}s elapsed)", flush=True)
        with open(OUT_JSON, "w") as f:        # checkpoint after each condition
            json.dump(results, f)
        print(f"[{cname}] done in {time.time() - t0:.0f}s -> {OUT_JSON}", flush=True)

    print("All conditions complete.")


if __name__ == "__main__":
    main()
