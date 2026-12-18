"""Steps 3-5 + bank assembly: generate, validate, split and report a
teacher-independent synthetic Circuit Decoding episode bank.

    .venv/bin/python distilling_paper/stage2/circuit/generate_episode_bank.py \
        --bank-name debug --n-target 100 --seed 1 --unique-theta
    .venv/bin/python distilling_paper/stage2/circuit/generate_episode_bank.py \
        --bank-name pilot --n-target 1000 --seed 2
    .venv/bin/python distilling_paper/stage2/circuit/generate_episode_bank.py \
        --bank-name main --n-target 6000 --seed 3

Output: data/circuit_decoding/episode_bank_<name>/{train,val,synthetic_test}.jsonl,
bank_manifest.json, dataset_report.json, dataset_report.md.

The official test manifest (official_test_manifest.py) is loaded every time and
its exclusion set is applied to every candidate.  No teacher is involved.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import subprocess
import sys
from collections import Counter
from typing import Dict, List, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
# Stage-1 model code lives next to this file (self-contained HPC bundle) or in the repo layout.
STAGE1_DIR = HERE if os.path.exists(os.path.join(HERE, "circuit_hypotheses.py")) else \
    os.path.abspath(os.path.join(HERE, "..", "..", "section2.1", "circuit"))
for p in (HERE, STAGE1_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from circuit_hypotheses import build_hypothesis_space  # noqa: E402
from circuit_generator import (ALLOCATION_MODES, GENERATOR_VERSION, INVENTORIES,  # noqa: E402
                               generate_episode, inventory_label)
from official_test_manifest import DATA_DIR, load_manifest, official_theta_set  # noqa: E402
from report_episode_bank import build_report, render_markdown  # noqa: E402
from split_episode_bank import SPLITS, split_by_theta  # noqa: E402
from validate_episode import validate_episode  # noqa: E402

SEED_STRIDE = 1_000_000          # candidate seed = base_seed * SEED_STRIDE + counter


def pool_hash(inv) -> str:
    lookups, _ = build_hypothesis_space(tuple(inv))
    return hashlib.sha256("\n".join(lookups).encode()).hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def inventory_targets(n_target: int, weights: Dict[Tuple[int, int, int], float]) -> Dict[Tuple[int, int, int], int]:
    """Largest-remainder rounding so the targets sum exactly to n_target."""
    tot = sum(weights.values())
    raw = {inv: n_target * w / tot for inv, w in weights.items()}
    base = {inv: int(v) for inv, v in raw.items()}
    for inv in sorted(raw, key=lambda i: raw[i] - base[i], reverse=True)[: n_target - sum(base.values())]:
        base[inv] += 1
    return base


# ---------------------------------------------------------------------------
def generate_bank(n_target: int, inventory_weights: Dict, seed: int, unique_theta: bool,
                  official_theta, allocation: str = "paper", max_attempts_factor: int = 100,
                  max_stall: int = 20_000, extra_meta: Dict | None = None, verbose: bool = True):
    """Returns (episodes, stats, validations).  Deterministic in (seed, args).

    Generation for an inventory stops when its target is met, when the attempt
    budget (max_attempts_factor * target) is exhausted, or when ``max_stall``
    consecutive candidates yield no new episode (the generator's program space
    is finite -- e.g. 296 distinct programs for 3/3/0 after excluding the
    official tables -- and the shortfall is recorded, never papered over)."""
    weights = {tuple(k) if not isinstance(k, str) else tuple(int(x) for x in k.split("/")): float(v)
               for k, v in inventory_weights.items()}
    targets = inventory_targets(n_target, weights)
    pools = {inv: frozenset(build_hypothesis_space(inv)[0]) for inv in INVENTORIES}
    stats = {"n_target": n_target, "targets": {inventory_label(i): t for i, t in targets.items()},
             "candidates": 0, "accepted": 0, "rejection_reasons": Counter(),
             "generator_exceptions": 0, "hard_failures": 0, "per_inventory": {}}
    episodes: List[dict] = []
    validations: List[dict] = []
    seen_theta: Dict[str, int] = {}
    seen_symbolic = set()
    counter = 0
    for inv in INVENTORIES:
        target = targets.get(inv, 0)
        st = {"target": target, "candidates": 0, "accepted": 0, "official_overlap_rejections": 0,
              "duplicate_theta_rejections": 0, "duplicate_symbolic_rejections": 0,
              "functional_duplicates_accepted": 0, "shortfall": 0, "stalled": False,
              "candidates_since_last_accept": 0}
        attempts = 0
        while st["accepted"] < target and attempts < max_attempts_factor * max(target, 1):
            if st["candidates_since_last_accept"] >= max_stall:
                st["stalled"] = True
                break
            s = seed * SEED_STRIDE + counter
            counter += 1
            attempts += 1
            stats["candidates"] += 1
            st["candidates"] += 1
            st["candidates_since_last_accept"] += 1
            meta = dict(extra_meta or {})
            meta["hypothesis_pool_version"] = meta.get("hypothesis_pool_versions", {}).get(inventory_label(inv), "")
            meta.pop("hypothesis_pool_versions", None)
            try:
                ep = generate_episode(inv, s, allocation=allocation, extra_meta=meta)
            except Exception as e:                       # plan 12: generator exceptions are counted
                stats["generator_exceptions"] += 1
                stats["rejection_reasons"]["generator_exception"] += 1
                validations.append({"seed": s, "inventory": inventory_label(inv), "accepted": False,
                                    "reason": "generator_exception", "checks": {}, "notes": [repr(e)]})
                continue
            v = validate_episode(ep, official_theta, pools[inv])
            validations.append({"seed": s, "inventory": inventory_label(inv), "accepted": v["accepted"],
                                "reason": v["reason"], "checks": v["checks"], "notes": v["notes"]})
            if v["hard_failure"]:
                stats["hard_failures"] += 1
                raise RuntimeError(f"hard validation failure ({v['reason']}) for seed {s}, "
                                   f"inventory {inv}: {v['notes']} -- generator / H_valid mismatch")
            if not v["accepted"]:
                stats["rejection_reasons"][v["reason"]] += 1
                if v["reason"] == "official_test_overlap":
                    st["official_overlap_rejections"] += 1
                continue
            sym = tuple(ep["circuits_hidden"])
            if sym in seen_symbolic:                      # identical program: never useful
                stats["rejection_reasons"]["duplicate_symbolic"] += 1
                st["duplicate_symbolic_rejections"] += 1
                continue
            if ep["theta_star"] in seen_theta:
                if unique_theta:
                    stats["rejection_reasons"]["duplicate_theta"] += 1
                    st["duplicate_theta_rejections"] += 1
                    continue
                st["functional_duplicates_accepted"] += 1
            seen_symbolic.add(sym)
            seen_theta[ep["theta_star"]] = seen_theta.get(ep["theta_star"], 0) + 1
            episodes.append(ep)
            st["accepted"] += 1
            stats["accepted"] += 1
            st["candidates_since_last_accept"] = 0
        st["shortfall"] = target - st["accepted"]
        stats["per_inventory"][inventory_label(inv)] = st
        if verbose:
            print(f"  inventory {inventory_label(inv)}: accepted {st['accepted']}/{target} "
                  f"from {st['candidates']} candidates (official overlap {st['official_overlap_rejections']}, "
                  f"dup theta {st['duplicate_theta_rejections']}, dup program {st['duplicate_symbolic_rejections']}"
                  + (f", SHORTFALL {st['shortfall']}" if st["shortfall"] else "")
                  + (" [stalled: program space exhausted]" if st["stalled"] else "") + ")", flush=True)
    stats["rejection_reasons"] = dict(stats["rejection_reasons"])
    return episodes, stats, validations


def save_bank(out_dir: str, splits: Dict[str, List[dict]], bank_manifest: dict, report: dict) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for name in SPLITS:
        with open(os.path.join(out_dir, f"{name}.jsonl"), "w") as f:
            for e in splits[name]:
                f.write(json.dumps(e) + "\n")
    with open(os.path.join(out_dir, "bank_manifest.json"), "w") as f:
        json.dump(bank_manifest, f, indent=1)
    with open(os.path.join(out_dir, "dataset_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    with open(os.path.join(out_dir, "dataset_report.md"), "w") as f:
        f.write(render_markdown(report))


def load_bank(out_dir: str) -> Dict[str, List[dict]]:
    splits = {}
    for name in SPLITS:
        with open(os.path.join(out_dir, f"{name}.jsonl")) as f:
            splits[name] = [json.loads(line) for line in f if line.strip()]
    return splits


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank-name", required=True, dest="bank_name")
    ap.add_argument("--n-target", type=int, required=True, dest="n_target")
    ap.add_argument("--seed", type=int, default=0, help="base generator seed")
    ap.add_argument("--unique-theta", action="store_true", dest="unique_theta",
                    help="one episode per unique theta* (else repeats with different programs allowed)")
    ap.add_argument("--allocation", choices=ALLOCATION_MODES, default="paper")
    ap.add_argument("--weights", type=str, default="1,1,1",
                    help="inventory weights for 3/3/0, 3/3/1, 1/5/2")
    ap.add_argument("--train-ratio", type=float, default=0.8, dest="train_ratio")
    ap.add_argument("--val-ratio", type=float, default=0.1, dest="val_ratio")
    ap.add_argument("--test-ratio", type=float, default=0.1, dest="test_ratio")
    ap.add_argument("--split-seed", type=int, default=0, dest="split_seed")
    ap.add_argument("--max-attempts-factor", type=int, default=100, dest="max_attempts_factor")
    ap.add_argument("--max-stall", type=int, default=20_000, dest="max_stall",
                    help="stop an inventory after this many consecutive candidates without a new episode")
    ap.add_argument("--out-root", type=str, default=DATA_DIR, dest="out_root")
    args = ap.parse_args()

    manifest = load_manifest()                                   # plan 3.3: loaded every time
    official = official_theta_set(manifest)
    w = [float(x) for x in args.weights.split(",")]
    inventory_weights = {inv: w[i] for i, inv in enumerate(INVENTORIES)}
    pool_versions = {inventory_label(inv): pool_hash(inv) for inv in INVENTORIES}
    extra_meta = {"bank_name": args.bank_name,
                  "created_with_git_commit": git_commit(),
                  "official_test_manifest_hash": manifest["manifest_sha256"],
                  "python_version": platform.python_version(),
                  "hypothesis_pool_versions": pool_versions}

    print(f"[{args.bank_name}] official exclusion set: {manifest['unique_theta_count']} tables "
          f"(sha256 {manifest['manifest_sha256'][:16]}...)")
    print(f"[{args.bank_name}] generating {args.n_target} episodes, allocation={args.allocation}, "
          f"unique_theta={args.unique_theta}, seed={args.seed}", flush=True)
    episodes, stats, validations = generate_bank(
        args.n_target, inventory_weights, args.seed, args.unique_theta, official,
        allocation=args.allocation, max_attempts_factor=args.max_attempts_factor,
        max_stall=args.max_stall, extra_meta=extra_meta)

    splits, assignment = split_by_theta(episodes, args.train_ratio, args.val_ratio,
                                        args.test_ratio, seed=args.split_seed)
    config = {"bank_name": args.bank_name, "n_target": args.n_target, "seed": args.seed,
              "unique_theta": args.unique_theta, "allocation": args.allocation,
              "inventory_weights": {inventory_label(k): v for k, v in inventory_weights.items()},
              "split_ratios": [args.train_ratio, args.val_ratio, args.test_ratio],
              "split_seed": args.split_seed, "max_attempts_factor": args.max_attempts_factor,
              "max_stall": args.max_stall,
              "generator_version": GENERATOR_VERSION, "seed_stride": SEED_STRIDE,
              "created_with_git_commit": extra_meta["created_with_git_commit"],
              "python_version": extra_meta["python_version"],
              "hypothesis_pool_versions": pool_versions,
              "official_test_manifest_hash": manifest["manifest_sha256"],
              "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
    report = build_report(args.bank_name, config, stats, splits, validations, manifest)
    bank_manifest = {"config": config, "generation_stats": stats,
                     "theta_split_assignment_counts": dict(Counter(assignment.values())),
                     "num_episodes": len(episodes), "num_unique_theta": len(assignment)}
    out_dir = os.path.join(args.out_root, f"episode_bank_{args.bank_name}")
    save_bank(out_dir, splits, bank_manifest, report)

    c, lk = report["counts"], report["leakage"]
    print(f"[{args.bank_name}] accepted {c['accepted_episodes']} / {c['total_generated_candidates']} candidates "
          f"({c['unique_theta_total']} unique theta*); rejections {c['rejection_reasons']}")
    print(f"[{args.bank_name}] splits: " + ", ".join(f"{s}={len(e)}" for s, e in splits.items())
          + f"; leakage {lk}")
    print(f"[{args.bank_name}] wrote {out_dir}/")


if __name__ == "__main__":
    main()
