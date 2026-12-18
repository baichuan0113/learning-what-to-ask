"""Stage 3b held-out evaluation state banks (plan sections 15-16): for every official episode of a task, histories from TWO
frozen policies that are NOT the policy under evaluation -- the reference-EIG greedy policy (argmax reference EIG, first index on
ties) and a uniform-random legal policy -- answered by the frozen environment (theta_star / secret / deterministic user); up to 4
decision states per rollout at the quantile rule over the eligible turns; 2 frozen K=8 candidate sets per state.  Evaluation only.

    python build/build_eval_state_bank.py --task circuit --rows 300 --out data/eval/circuit_official300/bank.jsonl [--policies eig,random]"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from adapters import get_adapter  # noqa: E402
from s3b_common import CONTRAST_TOL, K, LETTERS, assert_no_label_in_prompt, make_example, prompt_template_sha256, quantile_turns, rng_for, write_jsonl  # noqa: E402


def rollout(ad, ep, policy, seed):
    """[(turn_index, history_pairs, legal_actions_before, state_snapshot_fn)] for the eligible decision turns of one rollout."""
    public = ep["public"]
    state = ad.new_state(public)
    history_pairs, history_actions = [], []
    per_turn = []
    rng = rng_for(seed, ad.task, "rollout", policy, ep["episode_id"])
    t = 0
    while not ad.done(ep, history_actions):
        legal = ad.legal(state)
        if not legal:
            break
        if len(legal) >= K:
            per_turn.append((t, list(history_pairs), list(legal)))
        if policy == "eig":
            e = ad.eig(state, legal)
            a = legal[int(np.argmax(e))]                       # first index on ties (documented)
        else:
            a = legal[int(rng.randint(len(legal)))]
        fb = ad.env_answer(ep, a)
        history_pairs.append((ad.payload(public, a), ad.feedback_str(public, a, fb)))
        history_actions.append((a, fb))
        ad.observe(state, a, fb)
        t += 1
    return per_turn, history_actions


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["circuit", "movie", "word"])
    ap.add_argument("--rows", type=int, default=None, help="first N official rows (default: all)")
    ap.add_argument("--policies", default="eig,random")
    ap.add_argument("--states-per-episode", type=int, default=4, dest="n_states")
    ap.add_argument("--sets-per-state", type=int, default=2, dest="n_sets")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    t0 = time.time()
    ad = get_adapter(args.task)
    eps = ad.official_episodes(args.rows)
    rows, n_low = [], 0
    for ep in eps:
        task_text = ad.task_text(ep["public"])
        for policy in args.policies.split(","):
            per_turn, actions = rollout(ad, ep, policy, args.seed)
            for i in quantile_turns(len(per_turn), args.n_states):
                t, hist, legal = per_turn[i]
                state = ad.new_state(ep["public"])
                for a, fb in actions[:t]:
                    ad.observe(state, a, fb)
                for s in range(args.n_sets):
                    rng = rng_for(args.seed, args.task, "eval", policy, ep["episode_id"], t, s)
                    idx = rng.choice(len(legal), size=K, replace=False)
                    cands = [legal[i] for i in idx]
                    eig = ad.eig(state, cands)
                    perm = rng.permutation(K)
                    cands = [cands[i] for i in perm]
                    eig = [float(eig[i]) for i in perm]
                    ex = make_example(args.task, "official", ep["episode_id"], t, s, policy, task_text, hist,
                                      [ad.payload(ep["public"], a) for a in cands], cands, eig, len(legal), args.seed,
                                      extra={"row_idx": ep["row_idx"], "rollout_length": len(actions)})
                    assert_no_label_in_prompt(ex)
                    n_low += ex["low_contrast"]
                    rows.append(ex)
    sha = write_jsonl(args.out, rows)
    pos = {L: 0 for L in LETTERS}
    for r in rows:
        pos[r["hard_target"]] += 1
    by_policy = {p: sum(1 for r in rows if r["policy"] == p) for p in args.policies.split(",")}
    man = {"task": args.task, "rows": len(eps), "row_range": [eps[0]["row_idx"], eps[-1]["row_idx"]] if eps else None, "policies": args.policies.split(","),
           "n_examples": len(rows), "n_examples_by_policy": by_policy, "n_low_contrast": n_low, "contrast_tol": CONTRAST_TOL,
           "states_per_episode": args.n_states, "sets_per_state": args.n_sets, "K": K, "seed": args.seed, "hard_target_position_counts": pos,
           "eig_spread_mean": float(np.mean([r["eig_spread"] for r in rows])) if rows else None, "prompt_template_sha256": prompt_template_sha256(),
           "out": os.path.abspath(args.out), "sha256": sha, "reference_method": rows[0]["reference_method"] if rows else None,
           "build_seconds": time.time() - t0, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "evaluation_only": True}
    with open(os.path.splitext(args.out)[0] + ".manifest.json", "w") as f:
        json.dump(man, f, indent=1)
    print(json.dumps({k: v for k, v in man.items() if k != "out"}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
