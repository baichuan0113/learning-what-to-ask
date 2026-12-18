"""MTP Circuit Decoding validation (Section 2.1, discrete latent state).

Same experimental structure as ../mtp_validation.py (movie recommendation),
with the continuous preference vector replaced by a DISCRETE latent: the joint
24-bit truth table theta* of three hidden Boolean circuits.  The posterior
family is therefore categorical over the enumerated valid hypothesis set
H_valid (see circuit_hypotheses.py) instead of a mean-field Gaussian.

Environment (benchmark as published, arianhosseini/mt_puzzles circuit_decoding,
300 episodes): the agent picks one (circuit, input) query a in {0..23} per
turn, the rule-based simulator returns the bit y = theta*[a] deterministically,
each query may be asked at most once, and the final answer is the full truth
table.  The MTP budget is 18 queries (+1 answer turn); we run all 24 so the
curve is complete and report Success@18 as the benchmark number.

Models (same episode, same hypothesis pool, same action space, same seeds):
  elbo_eig     categorical sequential ELBO posterior + max-EIG query (teacher)
  elbo_random  same posterior, uniform-random unqueried action
  oracle       exact Bayes over H_valid (noiseless 0/1 likelihood) + exact EIG

Categorical sequential ELBO (research plan section 19/29): logits lambda_t in
R^K, q_t = softmax(lambda_t), initialised at the previous posterior and
optimised with Adam on
    L_t = E_{q_t}[log p_eps(y_t | theta, a_t)] - beta * KL(q_t || q_{t-1}),
with the softened likelihood p_eps = 1-eps if f_theta(a_t) = y_t else eps.
The expectation is exact (sum over K), no Monte Carlo.  The posterior is then
frozen and becomes the next turn's prior, exactly the recipe used by the
Gaussian ELBO in the movie experiment.

EIG (plan section 20/30): EIG(a) = H[p_t(y|a)] - E_q H[p(y|theta,a)].  For a
deterministic simulator the conditional entropy is 0 (oracle) or the constant
H(eps) (ELBO), so max-EIG = "split the posterior mass as evenly as possible",
i.e. generalised binary search.  Uncertainty sampling therefore coincides with
EIG here and is not run separately.  Ties (very common with 0/1 predictions)
are broken uniformly at random with the episode seed, for every policy.

Diagnostics: alongside every run we maintain a *shadow* exact posterior on the
same query history, which gives (i) the version-space size, (ii) the TV
distance between the ELBO posterior and the exact one, (iii) the mass the ELBO
leaks onto hypotheses already refuted by the data, and (iv) per-turn
query-policy agreement with / exact-EIG regret against the exact-EIG oracle
(plan section 36).  All interactions [action, answer] are recorded.

Run:
    .venv/bin/python distilling_paper/section2.1/circuit/circuit_validation.py            # full
    .venv/bin/python distilling_paper/section2.1/circuit/circuit_validation.py --limit 3  # pilot
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from typing import Dict, List

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from circuit_hypotheses import (N_ACTIONS, N_CIRCUITS, N_ROWS,  # noqa: E402
                                build_hypothesis_space, load_episodes)

OUT_JSON = os.path.join(HERE, "results_circuit.json")

TURNS = N_ACTIONS        # 24 = every distinct query once (complete curve)
BENCH_TURNS = 18         # MTP interaction budget
SEEDS = 5                # paired seeds per episode (random policy + tie-breaks)
INNER_STEPS = 80         # Adam steps per ELBO update   (plan section 29)
LR = 5e-2
BETA = 1.0
EPS_LIK = 0.01           # softened likelihood for the ELBO (plan section 18)
TIE_TOL = 1e-9
MODELS = ["elbo_eig", "elbo_random", "oracle"]
METRICS = ["success", "bit_acc", "p_true", "entropy_bits", "n_consistent",
           "tv_to_exact", "leaked_mass"]
STEP_METRICS = ["agree", "regret_bits", "eig_chosen_bits"]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def binary_entropy_bits(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))


def entropy_bits(w: np.ndarray) -> float:
    w = w[w > 0]
    return float(-(w * np.log2(w)).sum())


def argmax_ties(scores: np.ndarray, rng: np.random.RandomState,
                tol: float = TIE_TOL) -> int:
    """argmax with uniform random tie-breaking among near-maximal entries."""
    cand = np.flatnonzero(scores >= scores.max() - tol)
    return int(cand[rng.randint(len(cand))]) if len(cand) > 1 else int(cand[0])


def action_name(a: int) -> str:
    c, i = divmod(a, N_ROWS)
    bits = ",".join(str((i >> (N_CIRCUITS - 1 - b)) & 1) for b in range(3))
    return f"{'ABC'[c]}({bits})"


# ---------------------------------------------------------------------------
# environment (owns the hidden truth table)
# ---------------------------------------------------------------------------
class CircuitEnvironment:
    def __init__(self, theta_star: np.ndarray):
        self._theta_star = theta_star

    def step(self, action: int) -> int:
        return int(self._theta_star[action])


# ---------------------------------------------------------------------------
# exact Bayes over H_valid + exact EIG (oracle; also the shadow diagnostic)
# ---------------------------------------------------------------------------
class ExactBayes:
    def __init__(self, pred: np.ndarray):
        self.pred = pred.astype(np.float64)                 # (K, 24)
        self.w = np.full(len(pred), 1.0 / len(pred))

    @property
    def probs(self) -> np.ndarray:
        return self.w

    def eig_bits(self, actions: np.ndarray) -> np.ndarray:
        p1 = self.w @ self.pred[:, actions]                 # P(y=1 | a, D_t)
        return binary_entropy_bits(p1)                      # H[y|theta,a] = 0

    def observe(self, action: int, y: int) -> None:
        w = self.w * (self.pred[:, action] == y)
        z = w.sum()
        if z <= 0:
            raise RuntimeError("ground truth missing from hypothesis space")
        self.w = w / z


# ---------------------------------------------------------------------------
# categorical sequential ELBO (variational posterior over H_valid)
# ---------------------------------------------------------------------------
class CategoricalELBO:
    def __init__(self, pred: np.ndarray, steps: int = INNER_STEPS, lr: float = LR,
                 beta: float = BETA, eps: float = EPS_LIK):
        self.pred_np = pred.astype(np.float64)
        self.pred = torch.tensor(pred, dtype=torch.float64)
        K = len(pred)
        self.q = torch.full((K,), 1.0 / K, dtype=torch.float64)   # uniform prior
        self.steps, self.lr, self.beta, self.eps = steps, lr, beta, eps
        self.last_elbo = 0.0

    @property
    def probs(self) -> np.ndarray:
        return self.q.numpy()

    def eig_bits(self, actions: np.ndarray) -> np.ndarray:
        pred = self.pred_np[:, actions]
        p1_theta = (1.0 - self.eps) * pred + self.eps * (1.0 - pred)   # (K, |A|)
        p1 = self.probs @ p1_theta
        # conditional entropy H(eps) is the same for every theta and action
        return binary_entropy_bits(p1) - float(binary_entropy_bits(np.array(self.eps)))

    def observe(self, action: int, y: int) -> None:
        prev = self.q
        log_prev = torch.log(prev + 1e-12)
        logits = log_prev.clone().requires_grad_(True)        # lambda_t <- lambda_{t-1}
        consistent = self.pred[:, action] == y
        log_lik = torch.where(consistent,
                              torch.tensor(np.log(1.0 - self.eps), dtype=torch.float64),
                              torch.tensor(np.log(self.eps), dtype=torch.float64))
        opt = torch.optim.Adam([logits], lr=self.lr)
        for _ in range(self.steps):
            opt.zero_grad()
            q = torch.softmax(logits, dim=0)
            expected_ll = (q * log_lik).sum()                 # exact E_q[log p_eps]
            kl = (q * (torch.log(q + 1e-12) - log_prev)).sum()
            elbo = expected_ll - self.beta * kl
            (-elbo).backward()
            opt.step()
        self.last_elbo = float(elbo.item())
        self.q = torch.softmax(logits, dim=0).detach()        # posterior -> next prior


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def table_to_str(table: np.ndarray) -> str:
    """Canonical 24-bit string of a truth-table row of ``pred``."""
    return "".join(str(int(b)) for b in table)


def compute_snapshot(probs: np.ndarray, ep: dict, pred: np.ndarray,
                     exact_w: np.ndarray, rng_map: np.random.RandomState):
    """Per-turn state snapshot: (metrics, map_idx, map_table_str).

    The MAP truth table is drawn ONCE here (uniform random tie-break among
    equal-probability hypotheses, seeded MAP RNG); the metrics and the captured
    MAP table therefore always refer to the same draw (Stage-2 plan 11.2)."""
    map_idx = argmax_ties(probs, rng_map, tol=probs.max() * 1e-9)
    table = pred[map_idx]
    truth = ep["theta_star"]
    metrics = {
        "success": float(np.array_equal(table, truth)),
        "bit_acc": float((table == truth).mean()),
        "p_true": float(probs[ep["theta_star_idx"]]),
        "entropy_bits": entropy_bits(probs),
        "n_consistent": float((exact_w > 0).sum()),          # version-space size
        "tv_to_exact": float(0.5 * np.abs(probs - exact_w).sum()),
        "leaked_mass": float(probs[exact_w == 0].sum()),
    }
    return metrics, int(map_idx), table_to_str(table)


def compute_metrics(probs: np.ndarray, ep: dict, pred: np.ndarray,
                    exact_w: np.ndarray, rng_map: np.random.RandomState) -> Dict[str, float]:
    """Compatibility wrapper: metrics only (same single MAP draw as compute_snapshot)."""
    return compute_snapshot(probs, ep, pred, exact_w, rng_map)[0]


# ---------------------------------------------------------------------------
# one episode, one model
# ---------------------------------------------------------------------------
def run_episode(ep: dict, model_name: str, seed: int, turns: int = TURNS,
                elbo_cfg: dict | None = None, capture_maps: bool = False) -> dict:
    """One teacher rollout.  With ``capture_maps=True`` the returned dict
    additionally carries ``map_idx`` / ``map_table`` (len turns + 1, one per
    recorded state t = 0..turns, canonical 24-bit strings); every pre-existing
    field is unchanged either way (same RNG consumption, same MAP draw)."""
    torch.manual_seed(seed)
    rng_policy = np.random.RandomState(seed)          # query selection / tie-breaks
    rng_map = np.random.RandomState(seed + 1)         # MAP tie-breaks (metrics only)
    lookups, pred = build_hypothesis_space(ep["inventory"])
    env = CircuitEnvironment(ep["theta_star"])
    shadow = ExactBayes(pred)                         # exact posterior on same history
    if model_name == "oracle":
        model = shadow
    else:
        model = CategoricalELBO(pred, **(elbo_cfg or {}))

    traj = {m: [] for m in METRICS}
    traj.update({m: [] for m in STEP_METRICS})
    traj["interactions"] = []
    traj["elbo"] = []
    if capture_maps:
        traj["map_idx"] = []
        traj["map_table"] = []
    available = list(range(N_ACTIONS))

    def record():
        metrics, map_idx, map_table = compute_snapshot(model.probs, ep, pred, shadow.w, rng_map)
        for m, v in metrics.items():
            traj[m].append(v)
        if capture_maps:
            traj["map_idx"].append(map_idx)
            traj["map_table"].append(map_table)

    record()                                          # t = 0 (prior)
    for _ in range(turns):
        avail = np.array(available)
        exact_eig = shadow.eig_bits(avail)            # reference scores (diagnostic)
        if model_name == "elbo_random":
            k = rng_policy.randint(len(avail))
        elif model_name == "oracle":
            k = argmax_ties(exact_eig, rng_policy)
        else:                                          # elbo_eig
            k = argmax_ties(model.eig_bits(avail), rng_policy)
        a = int(avail[k])
        best = float(exact_eig.max())
        traj["agree"].append(float(exact_eig[k] >= best - TIE_TOL))
        traj["regret_bits"].append(best - float(exact_eig[k]))
        traj["eig_chosen_bits"].append(float(exact_eig[k]))

        y = env.step(a)
        traj["interactions"].append([a, y])
        available.remove(a)
        if model is not shadow:
            model.observe(a, y)
            traj["elbo"].append(model.last_elbo)
        shadow.observe(a, y)
        record()
    return traj


def worker(job):
    u, s, ep, model_name, turns, elbo_cfg = job
    torch.set_num_threads(1)
    t0 = time.time()
    traj = run_episode(ep, model_name, seed=10_000 * u + s, turns=turns,
                       elbo_cfg=elbo_cfg)
    traj["wall_time"] = time.time() - t0
    return u, s, model_name, traj


# ---------------------------------------------------------------------------
# aggregation helpers (also used by the report / figure scripts)
# ---------------------------------------------------------------------------
def solve_turns(success: np.ndarray, turns: int) -> np.ndarray:
    """Stable solve turn per run: first t after which the MAP table stays
    correct through the last turn; turns+1 if never (censored)."""
    n, T1 = success.shape
    out = np.full(n, turns + 1, dtype=float)
    for r in range(n):
        s = success[r]
        if s[-1] == 1:
            fails = np.flatnonzero(s == 0)
            out[r] = float(fails[-1] + 1) if len(fails) else 0.0
    return out


def summarize(runs: dict, episodes: List[dict], run_index: List[List[int]],
              turns: int, models: List[str]) -> str:
    lines = []
    inv_of_run = np.array([episodes[u]["inventory"][2] for u, _ in run_index])  # #NOT
    checkpoints = [c for c in (6, 12, BENCH_TURNS, turns) if c <= turns]
    hdr = f"{'metric':<26}" + "".join(f"{m:>14}" for m in models)
    lines.append(hdr)
    for c in checkpoints:
        row = f"{'Success@%d' % c:<26}"
        for m in models:
            a = np.array(runs[m]["success"])[:, c]
            row += f"  {a.mean():>7.3f}±{a.std()/np.sqrt(len(a)):.3f}"
        lines.append(row)
    for name, key in [("BitAcc@%d" % BENCH_TURNS, "bit_acc"), ("p_true@%d" % BENCH_TURNS, "p_true"),
                      ("Entropy(bits)@%d" % BENCH_TURNS, "entropy_bits"),
                      ("VersionSpace@%d" % BENCH_TURNS, "n_consistent"),
                      ("TV(q,exact)@%d" % BENCH_TURNS, "tv_to_exact")]:
        row = f"{name:<26}"
        for m in models:
            a = np.array(runs[m][key])[:, min(BENCH_TURNS, turns)]
            row += f"  {a.mean():>7.3f}±{a.std()/np.sqrt(len(a)):.3f}"
        lines.append(row)
    row = f"{'Solve turn (mean)':<26}"
    for m in models:
        st = solve_turns(np.array(runs[m]["success"]), turns)
        row += f"  {st.mean():>7.3f}±{st.std()/np.sqrt(len(st)):.3f}"
    lines.append(row)
    row = f"{'Solved by %d (frac)' % BENCH_TURNS:<26}"
    for m in models:
        st = solve_turns(np.array(runs[m]["success"]), turns)
        a = (st <= BENCH_TURNS).astype(float)
        row += f"  {a.mean():>7.3f}±{a.std()/np.sqrt(len(a)):.3f}"
    lines.append(row)
    for name, key in [("Oracle-agreement (t<=%d)" % BENCH_TURNS, "agree"),
                      ("Exact-EIG regret bits", "regret_bits")]:
        row = f"{name:<26}"
        for m in models:
            a = np.array(runs[m][key])[:, :BENCH_TURNS].mean(1)
            row += f"  {a.mean():>7.3f}±{a.std()/np.sqrt(len(a)):.3f}"
        lines.append(row)
    row = f"{'Wall time / run (s)':<26}"
    for m in models:
        a = np.array(runs[m]["wall_time"])
        row += f"  {a.mean():>7.3f}±{a.std()/np.sqrt(len(a)):.3f}"
    lines.append(row)
    lines.append("")
    lines.append(f"Success@{BENCH_TURNS} by inventory (#NOT gates: 0 -> K=252, 1 -> K=3924, 2 -> K=2886)")
    for nn in sorted(set(inv_of_run.tolist())):
        row = f"{'  NOT=%d' % nn:<26}"
        sel = inv_of_run == nn
        for m in models:
            a = np.array(runs[m]["success"])[sel, min(BENCH_TURNS, turns)]
            row += f"  {a.mean():>7.3f}±{a.std()/np.sqrt(len(a)):.3f}"
        lines.append(row)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="episodes (default all 300)")
    ap.add_argument("--seeds", type=int, default=SEEDS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--models", type=str, default=",".join(MODELS))
    ap.add_argument("--turns", type=int, default=TURNS)
    ap.add_argument("--inner-steps", type=int, default=INNER_STEPS, dest="inner_steps")
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--beta", type=float, default=BETA)
    ap.add_argument("--eps", type=float, default=EPS_LIK)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()
    models = args.models.split(",")
    out_json = args.out or OUT_JSON
    elbo_cfg = dict(steps=args.inner_steps, lr=args.lr, beta=args.beta, eps=args.eps)

    print("Loading + validating MTP circuit_decoding episodes ...", flush=True)
    episodes = load_episodes(args.limit)
    print(f"  {len(episodes)} episodes | seeds/episode: {args.seeds} | turns: {args.turns} "
          f"| models: {models} | ELBO cfg: {elbo_cfg}", flush=True)
    for key in sorted(set(e["inventory"] for e in episodes)):
        lookups, _ = build_hypothesis_space(key)
        n = sum(e["inventory"] == key for e in episodes)
        print(f"  inventory AND={key[0]} OR={key[1]} NOT={key[2]}: {n} episodes, "
              f"K={len(lookups)} hypotheses ({np.log2(len(lookups)):.1f} bits)", flush=True)

    run_index = [[u, s] for u in range(len(episodes)) for s in range(args.seeds)]
    jobs = [(u, s, episodes[u], name, args.turns, elbo_cfg)
            for name in models for u, s in run_index]
    runs = {name: {} for name in models}
    t0, done = time.time(), 0
    with Pool(args.workers) as pool:
        for u, s, name, traj in pool.imap_unordered(worker, jobs, chunksize=4):
            r = u * args.seeds + s
            for m in traj:
                runs[name].setdefault(m, [None] * len(run_index))[r] = traj[m]
            done += 1
            if done % 500 == 0 or done == len(jobs):
                rate = done / (time.time() - t0)
                print(f"  {done}/{len(jobs)} runs ({rate:.1f}/s, "
                      f"~{(len(jobs)-done)/rate/60:.1f} min left)", flush=True)

    with open(out_json, "w") as f:
        json.dump({"config": {"turns": args.turns, "bench_turns": BENCH_TURNS,
                              "seeds": args.seeds, "n_episodes": len(episodes),
                              "elbo": elbo_cfg, "tie_tol": TIE_TOL,
                              "models": models, "prior": "uniform over H_valid"},
                   "episodes": [{"row_idx": e["row_idx"], "key": e["key"],
                                 "inventory": list(e["inventory"]),
                                 "theta_star_idx": e["theta_star_idx"],
                                 "K": len(build_hypothesis_space(e["inventory"])[0]),
                                 "avg_reveals": e["avg_reveals"]} for e in episodes],
                   "run_index": run_index,
                   "runs": runs}, f)

    print(f"\n=== Results (mean +/- SEM over {len(run_index)} runs = "
          f"{len(episodes)} episodes x {args.seeds} seeds) ===")
    print(summarize(runs, episodes, run_index, args.turns, models))
    print(f"\nWrote {out_json} ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
