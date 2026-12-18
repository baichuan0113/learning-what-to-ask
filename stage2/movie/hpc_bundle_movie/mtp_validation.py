"""Full MTP Movie Recommendation validation (Stage 1A, Section 2.1).

Runs the benchmark *as published*: all 1,000 episodes of
``arianhosseini/mt_puzzles`` (movie_recommendation), 10 pairwise questions on
the 20 seen movies, final recommendation evaluated on the 40 unseen movies.
Primary metric = final recommendation accuracy P(top-1 correct); rank / NDCG@5
/ cos(mu_t, theta*) / predictive std are kept as mechanistic diagnostics.

Models (same dialogue loop, same simulated user, tau = 0.1):
  elbo_eig      ELBO variational posterior + max-EIG pair selection (teacher)
  elbo_random   same posterior, uniform-random pairs
  elbo_unc      same posterior, uncertainty sampling: pair with predicted
                choice probability closest to 50/50 (simple baseline)
  oracle        Discrete Bayes + EIG near-oracle: the MTP user weights lie on
                the grid {0.0,...,0.9}^8 (10^8 hypotheses, too many to
                enumerate), so we run *exact* Bayesian reweighting over
                N_PARTICLES grid samples per episode with closed-form EIG pair
                selection. It knows the grid + likelihood, NOT the true theta.

Environment mechanics (episode loading / z-scoring, the simulated user, the
ELBO model, EIG scoring, metrics) are imported from test/run_experiment.py so
the ELBO rows are produced by the identical code path used before. All
quantities live in the standardized space where utility DIFFERENCES equal the
raw ones, so the oracle's exact Bradley-Terry likelihood matches the user.

Run:
    .venv/bin/python distilling_paper/section2.1/mtp_validation.py            # full
    .venv/bin/python distilling_paper/section2.1/mtp_validation.py --limit 4  # pilot
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
# Dependencies live next to this file (self-contained HPC bundle: run_experiment.py,
# latent_pref/, constrained_elbo.py) or in the repo layout (test/, repo root).
for _p in (REPO, os.path.join(REPO, "test"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_experiment as rex  # test/run_experiment.py
from latent_pref import LatentPreferenceModel
from constrained_elbo import ConstrainedELBO

OUT_JSON = os.path.join(HERE, "results_mtp.json")

TURNS = 10           # benchmark interaction budget
TAU = 0.1
PRIOR_VAR = 1.0
INNER_STEPS = 50
EIG_SAMPLES = 64
N_PARTICLES = 200_000
GRID = np.arange(10) / 10.0          # {0.0, ..., 0.9} per attribute
MODELS = ["elbo_eig", "elbo_random", "elbo_unc", "oracle"]


# ---------------------------------------------------------------------------
# Discrete-grid particle near-oracle
# ---------------------------------------------------------------------------
class DiscreteBayesOracle:
    """Exact Bayes over grid-sampled preference hypotheses + closed-form EIG."""

    def __init__(self, ep: dict, seed: int, n_particles: int = N_PARTICLES):
        rng = np.random.RandomState(seed)
        theta = GRID[rng.randint(0, len(GRID), size=(n_particles, 8))]
        # Standardized-space hypotheses: theta_eff_k = theta_k * col_std, so
        # standardized utility differences equal raw ones and the exact
        # Bradley-Terry likelihood matches the simulated user. col_std comes
        # from the item pool, not from the ground-truth theta.
        self.theta_eff = torch.tensor(theta, dtype=torch.float) * ep["col_std"]
        self.u_seen = ep["seen"] @ self.theta_eff.T        # (20, N)
        self.u_unseen = ep["unseen"] @ self.theta_eff.T    # (40, N)
        self.log_w = torch.zeros(n_particles)
        self.pairs = torch.tensor(rex.ALL_PAIRS)           # (190, 2)

    @property
    def w(self) -> torch.Tensor:
        return torch.softmax(self.log_w, dim=0)

    def select_query(self):
        w = self.w
        d = (self.u_seen[self.pairs[:, 0]] - self.u_seen[self.pairs[:, 1]]) / TAU
        p = torch.sigmoid(d)                               # (190, N) P(pick i | k)
        marg = p @ w                                       # (190,)
        hb = lambda q: -(q.clamp(1e-12, 1 - 1e-12).log() * q
                         + (1 - q).clamp(1e-12, 1 - 1e-12).log() * (1 - q))
        eig = hb(marg) - hb(p) @ w
        i, j = self.pairs[int(eig.argmax())]
        return int(i), int(j)

    def observe_pair(self, i: int, j: int, picked_i: bool):
        logit = (self.u_seen[i] - self.u_seen[j]) / TAU
        self.log_w += torch.nn.functional.logsigmoid(logit if picked_i else -logit)

    def metrics(self, ep: dict):
        w = self.w
        pred = (self.u_unseen @ w).numpy()                 # posterior-mean utilities
        mu = self.theta_eff.T @ w                          # (8,) posterior mean
        cos = float(torch.nn.functional.cosine_similarity(mu, ep["theta_eff"], dim=0))
        var = (self.u_unseen ** 2) @ w - (self.u_unseen @ w) ** 2
        pred_std = float(var.clamp_min(0).sqrt().mean())
        return rex.eval_scores(pred, ep, pred_std=pred_std, cos=cos)


# ---------------------------------------------------------------------------
# One episode, one model
# ---------------------------------------------------------------------------
def run_episode(ep: dict, model_name: str, seed: int, variant: str = "plain",
                turns: int = TURNS):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    user = rex.SimUser(ep["u_true_seen"].clone(), temperature=TAU, seed=seed)

    if model_name == "oracle":
        oracle = DiscreteBayesOracle(ep, seed)
        traj = {m: [] for m in rex.METRICS}
        traj["interactions"] = []
        for m, v in oracle.metrics(ep).items():
            traj[m].append(v)
        for _ in range(turns):
            i, j = oracle.select_query()
            c = user.choose_pair(i, j)
            traj["interactions"].append([int(i), int(j), int(c)])
            oracle.observe_pair(i, j, picked_i=(c == i))
            for m, v in oracle.metrics(ep).items():
                traj[m].append(v)
        return traj

    if variant == "tau":
        # Range fix + true response temperature in the model's likelihood/EIG.
        model = ConstrainedELBO(col_std=ep["col_std"], dim=8,
                                prior_var=PRIOR_VAR, tau=TAU)
    elif variant == "constrained":
        # Task-specific range fix: theta = 0.9*sigmoid(z), z ~ N(mu, sigma^2).
        model = ConstrainedELBO(col_std=ep["col_std"], dim=8,
                                prior_var=PRIOR_VAR)
    else:
        model = LatentPreferenceModel(item_embeddings=ep["unseen"], dim=8,
                                      prior_var=PRIOR_VAR)
    traj = {m: [] for m in rex.METRICS}
    traj["interactions"] = []

    def record():
        for m, v in rex.model_metrics(model, ep).items():
            traj[m].append(v)
        if hasattr(model, "component_stats"):
            for m, v in model.component_stats().items():
                traj.setdefault(m, []).append(v)

    record()
    for _ in range(turns):
        if model_name == "elbo_eig":
            kind, q = rex.select_query("active", ["pair"], model, ep, rng,
                                       EIG_SAMPLES, max_sets=0)
            i, j = q
        elif model_name == "elbo_random":
            i, j = rex.ALL_PAIRS[rng.randint(len(rex.ALL_PAIRS))]
        else:  # elbo_unc: pair whose predicted outcome is closest to 50/50
            mu, _ = model.q.detach_params()
            du = ep["seen"] @ mu
            pairs = np.array(rex.ALL_PAIRS)
            gap = np.abs((du[pairs[:, 0]] - du[pairs[:, 1]]).numpy())
            i, j = pairs[int(gap.argmin())]
        i, j = int(i), int(j)
        c = user.choose_pair(i, j)
        traj["interactions"].append([i, j, int(c)])
        r = j if c == i else i
        model.observe_pairwise(ep["seen"][c], ep["seen"][r],
                               steps=INNER_STEPS, lr=5e-2)
        record()
    return traj


def worker(job):
    u, ep, model_name, variant, turns = job
    torch.set_num_threads(1)
    t0 = time.time()
    traj = run_episode(ep, model_name, seed=10_000 * u, variant=variant,
                       turns=turns)
    return u, model_name, traj, time.time() - t0


# ---------------------------------------------------------------------------
_MANIFEST_CANDIDATES = [
    os.path.join(HERE, "data", "movie_recommendation", "official_test_manifest.json"),   # HPC bundle
    os.path.join(HERE, "..", "stage2", "movie", "data", "movie_recommendation",
                 "official_test_manifest.json"),                                          # repo layout
]
_OFFICIAL_ROWS = None


def official_rows():
    """The 1,000 official movie_recommendation rows (all dataset columns).
    Source: the Hugging Face dataset when reachable and MTP_OFFLINE is unset,
    otherwise the frozen manifest written by stage2/movie/official_test_manifest_movie.py
    (env MTP_MOVIE_MANIFEST overrides the search path)."""
    global _OFFICIAL_ROWS
    if _OFFICIAL_ROWS is not None:
        return _OFFICIAL_ROWS
    rows = None
    if not os.environ.get("MTP_OFFLINE"):
        try:
            from datasets import load_dataset
            ds = load_dataset("arianhosseini/mt_puzzles", "movie_recommendation")["test"]
            rows = [ds[i] for i in range(len(ds))]
        except Exception as e:                       # no package / no network / no cache
            print(f"[mtp_validation] HF dataset unavailable ({type(e).__name__}); "
                  f"using the frozen official manifest", file=sys.stderr)
    if rows is None:
        for p in [os.environ.get("MTP_MOVIE_MANIFEST", "")] + _MANIFEST_CANDIDATES:
            if p and os.path.exists(p):
                with open(p) as f:
                    rows = json.load(f)["rows"]
                break
        else:
            raise FileNotFoundError("movie official_test_manifest.json not found; set MTP_MOVIE_MANIFEST "
                                    "or run stage2/movie/official_test_manifest_movie.py (needs internet)")
    _OFFICIAL_ROWS = rows
    return rows


def load_all_episodes(limit=None):
    """All 1,000 benchmark rows (not a subsample), with col_std attached."""
    ds = official_rows()
    n = len(ds) if limit is None else min(limit, len(ds))
    episodes = []
    for i in range(n):
        row = ds[i]
        theta = torch.tensor(row["user_preference_function"], dtype=torch.float)
        seen_raw = torch.tensor(row["seen_movies_attribute_scores"], dtype=torch.float)
        unseen_raw = torch.tensor(row["unseen_movies_attribute_scores"], dtype=torch.float)
        pool = torch.cat([seen_raw, unseen_raw], dim=0)
        m, s = pool.mean(0), pool.std(0).clamp_min(rex.EPS)
        episodes.append({
            "row_idx": i,
            "theta_eff": theta * s,
            "col_std": s,
            "seen": (seen_raw - m) / s,
            "unseen": (unseen_raw - m) / s,
            "u_true_unseen": unseen_raw @ theta,
            "u_true_seen": seen_raw @ theta,
        })
    return episodes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="episodes (default all 1000)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--models", type=str, default=",".join(MODELS))
    ap.add_argument("--constrained", action="store_true",
                    help="use the 0.9*sigmoid(z) range-constrained ELBO for "
                         "the elbo_* models (oracle unaffected)")
    ap.add_argument("--tau-aware", action="store_true", dest="tau_aware",
                    help="constrained ELBO whose likelihood and EIG use the "
                         "true response temperature tau (elbo_* models only)")
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--turns", type=int, default=TURNS)
    args = ap.parse_args()
    models = args.models.split(",")
    out_json = args.out or OUT_JSON

    print("Loading MTP movie_recommendation episodes ...", flush=True)
    episodes = load_all_episodes(args.limit)
    print(f"  {len(episodes)} episodes | models: {models}", flush=True)

    variant = "tau" if args.tau_aware else ("constrained" if args.constrained
                                            else "plain")
    jobs = [(u, ep, name, variant if name != "oracle" else "plain", args.turns)
            for name in models for u, ep in enumerate(episodes)]
    runs = {name: {} for name in models}
    t0, done = time.time(), 0
    with Pool(args.workers) as pool:
        for u, name, traj, dt in pool.imap_unordered(worker, jobs, chunksize=4):
            for m in traj:
                runs[name].setdefault(m, [None] * len(episodes))[u] = traj[m]
            done += 1
            if done % 100 == 0:
                rate = done / (time.time() - t0)
                print(f"  {done}/{len(jobs)} episodes "
                      f"({rate:.2f}/s, ~{(len(jobs)-done)/rate/60:.0f} min left)",
                      flush=True)

    with open(out_json, "w") as f:
        json.dump({"config": {"turns": args.turns, "tau": TAU, "prior_var": PRIOR_VAR,
                              "inner_steps": INNER_STEPS, "eig_samples": EIG_SAMPLES,
                              "n_particles": N_PARTICLES,
                              "variant": variant,
                              "n_episodes": len(episodes), "channels": ["pair"]},
                   "runs": runs}, f)

    print("\n=== Final-turn (mean +/- SEM over episodes) ===")
    show = ["top1", "rank_true_best", "ndcg5", "cos", "pred_std"]
    header = "metric          " + "".join(f"{n:>16}" for n in models)
    print(header)
    for m in show:
        line = f"{m:<16}"
        for name in models:
            arr = np.array(runs[name][m])[:, -1]
            line += f"  {arr.mean():>7.3f}±{arr.std()/np.sqrt(len(arr)):.3f}"
        print(line)
    print(f"\nWrote {out_json} ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
