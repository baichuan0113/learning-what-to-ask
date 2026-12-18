"""Stage-1 Word Guess evaluation on the official 400 rows (plan sections 14-15, 22-23).

    python stage1_word_guess/run_eval.py --method elbo_eig --seeds 0 1 2 3 4 --out results/word_guess/elbo_eig
    (--dataset / --subset / --split are accepted for the record; rows always come from the frozen manifest)

One JSONL record per (method, episode, seed) with the full per-turn trace (plan section 23) in <out>/episodes.jsonl,
plus <out>/run_info.json.  Resumable: existing records are kept.  CPU only (multiprocessing).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import sys
import time
from multiprocessing import Pool
from typing import List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from beliefs import ELBO_LR_DEFAULT, ELBO_STEPS_DEFAULT, CategoricalELBOBelief, ExactBayesBelief, entropy_nats  # noqa: E402
from data import DATASET, MAX_TURNS, SPLIT, SUBSET, load_manifest, sha256_file  # noqa: E402
from env import WordGuessEnv  # noqa: E402
from feedback import ALL_GREEN_CODE, feedback_matrix  # noqa: E402
from policies import COMMIT_THRESHOLD, METHODS, select_action  # noqa: E402

SCHEMA = "word_guess_stage1_episode_v1"
DEFAULTS = {"max_turns": MAX_TURNS, "beta": 1.0, "epsilon": 1e-6, "elbo_steps": ELBO_STEPS_DEFAULT, "elbo_lr": ELBO_LR_DEFAULT,
            "commit_threshold": COMMIT_THRESHOLD, "seeds": [0, 1, 2, 3, 4]}
CODE_FILES = ("feedback.py", "data.py", "env.py", "beliefs.py", "eig.py", "policies.py", "run_eval.py")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_episode(row: dict, method: str, seed: int, cfg: dict) -> dict:
    """One episode.  The environment alone receives the secret; the policy sees the vocabulary, the history (through
    the belief) and the feedback matrix of the vocabulary."""
    t0 = time.time()
    vocab = tuple(row["wordle_vocab"])
    env = WordGuessEnv(vocab, row["secret_word"], cfg["max_turns"])
    fb = feedback_matrix(vocab)                                   # depends on the vocabulary only
    rng = np.random.RandomState(10_000 * int(row["episode_id"]) + int(seed))
    if method == "exact_eig":
        belief = ExactBayesBelief(fb)
    else:
        belief = CategoricalELBOBelief(fb, steps=cfg["elbo_steps"], lr=cfg["elbo_lr"], beta=cfg["beta"], eps=cfg["epsilon"])
    shadow = ExactBayesBelief(fb)                                 # diagnostics only: consistent-candidate count
    used = np.zeros(len(vocab), dtype=bool)
    turns, kls, elbos = [], [], []
    solved, attempts = False, cfg["max_turns"]
    for t in range(1, cfg["max_turns"] + 1):
        probs = belief.probs
        sel = select_action(method, probs, used, fb, rng=rng, eps=cfg["epsilon"], commit_threshold=cfg["commit_threshold"])
        a = int(sel["action_idx"])
        assert not used[a] and 0 <= a < len(vocab)
        step = env.step(vocab[a])                                 # feedback from the environment (secret stays inside)
        used[a] = True
        turns.append({"turn": t, "guess": vocab[a], "action_idx": a, "feedback_code": step.code, "feedback": list(step.feedback),
                      "belief_entropy_before": entropy_nats(probs), "q_secret_before": float(probs[env.secret_idx]),
                      "n_consistent_before": shadow.n_consistent, "selected_eig": sel["selected_eig"],
                      "max_posterior_before": sel["max_posterior"], "commit": bool(sel["commit"]),
                      "commit_fallback": bool(sel["commit_fallback"]), "n_eig_tied": sel["n_tied"], "n_legal": sel["n_legal"]})
        if step.code == ALL_GREEN_CODE:
            solved, attempts = True, t
            break
        belief.update(a, step.code)
        shadow.update(a, step.code)
        if method != "exact_eig":
            kls.append(belief.last_kl_to_analytic)
            elbos.append(belief.last_elbo)
            turns[-1]["elbo_after"] = belief.last_elbo
            turns[-1]["kl_to_analytic_after"] = belief.last_kl_to_analytic
        turns[-1]["q_secret_after"] = float(belief.probs[env.secret_idx])
        turns[-1]["n_consistent_after"] = shadow.n_consistent
    assert env.solved == solved
    return {"schema_version": SCHEMA, "method": method, "seed": int(seed), "episode_id": int(row["episode_id"]), "key": row["key"],
            "vocab_group_id": row["vocab_group_id"], "solved": bool(solved), "attempts": int(attempts), "max_turns": cfg["max_turns"],
            "final_guess": turns[-1]["guess"], "secret_word": row["secret_word"], "first_guess": turns[0]["guess"],
            "commit_turn": next((t["turn"] for t in turns if t["commit"]), None),
            "n_commit_fallback": sum(t["commit_fallback"] for t in turns),
            "elbo_max_kl_to_analytic": (max(kls) if kls else None), "elbo_mean_kl_to_analytic": (float(np.mean(kls)) if kls else None),
            "rng_seed": 10_000 * int(row["episode_id"]) + int(seed), "wall_time_s": time.time() - t0, "config": cfg, "turns": turns}


def _worker(job):
    row, method, seed, cfg = job
    import torch
    torch.set_num_threads(1)
    return run_episode(row, method, seed, cfg)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--subset", default=SUBSET)
    ap.add_argument("--split", default=SPLIT)
    ap.add_argument("--method", required=True, choices=list(METHODS))
    ap.add_argument("--max-turns", type=int, default=DEFAULTS["max_turns"], dest="max_turns")
    ap.add_argument("--beta", type=float, default=DEFAULTS["beta"])
    ap.add_argument("--epsilon", type=float, default=DEFAULTS["epsilon"])
    ap.add_argument("--elbo-steps", type=int, default=DEFAULTS["elbo_steps"], dest="elbo_steps")
    ap.add_argument("--elbo-lr", type=float, default=DEFAULTS["elbo_lr"], dest="elbo_lr")
    ap.add_argument("--commit-threshold", type=float, default=DEFAULTS["commit_threshold"], dest="commit_threshold")
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULTS["seeds"])
    ap.add_argument("--limit", type=int, default=None, help="first N episodes (smoke)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    assert (args.dataset, args.subset, args.split) == (DATASET, SUBSET, SPLIT), "rows come from the frozen official manifest"
    cfg = {"max_turns": args.max_turns, "beta": args.beta, "epsilon": args.epsilon, "elbo_steps": args.elbo_steps,
           "elbo_lr": args.elbo_lr, "commit_threshold": args.commit_threshold}
    m = load_manifest()
    rows = m["rows"] if args.limit is None else m["rows"][:args.limit]
    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, "episodes.jsonl")
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r.get("method") == args.method and r.get("config") == cfg:
                        done.add((r["episode_id"], r["seed"]))
    jobs = [(row, args.method, s, cfg) for row in rows for s in args.seeds if (row["episode_id"], s) not in done]
    log(f"{args.method}: {len(rows)} episodes x {len(args.seeds)} seeds; {len(done)} done, {len(jobs)} to run; cfg {cfg}")
    t0, n = time.time(), 0
    with open(out_path, "a") as f, Pool(args.workers) as pool:
        for rec in pool.imap_unordered(_worker, jobs, chunksize=4):
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")
            f.flush()
            n += 1
            if n % 200 == 0 or n == len(jobs):
                log(f"  {n}/{len(jobs)} runs ({n / (time.time() - t0):.1f}/s)")
    import torch
    info = {"method": args.method, "command": " ".join([os.path.basename(sys.executable), os.path.relpath(__file__, BUNDLE)] + (argv if argv is not None else sys.argv[1:])),
            "config": cfg, "seeds": args.seeds, "n_episodes": len(rows), "limit": args.limit, "workers": args.workers,
            "dataset": {"name": DATASET, "subset": SUBSET, "split": SPLIT, "revision": m["dataset_revision"],
                        "source_file_sha256": m["source_file_sha256"], "manifest_rows_sha256": m["manifest_sha256"]},
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__, "hostname": platform.node()},
            "code_sha256": {f: sha256_file(os.path.join(HERE, f)) for f in CODE_FILES},
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "wall_time_s": time.time() - t0}
    with open(os.path.join(args.out, "run_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    log(f"wrote {out_path} (+ run_info.json) in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
