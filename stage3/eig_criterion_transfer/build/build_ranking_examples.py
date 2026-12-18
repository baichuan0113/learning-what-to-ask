"""Stage 3b source ranking datasets (plan sections 8-11): frozen source dialogues -> decision states (quantile rule over the
eligible turns, i.e. turns with >= K legal next actions) -> K random legal candidates (reference EIG computed for the candidates
at that state, order shuffled by a frozen RNG, letters A-H) -> soft / hard targets.  Optionally (amendment 2, the bridge to the
paper's method) the ELBO+EIG teacher's own next action is forced into the set (--include-teacher-action), written as a separate
dataset variant on the SAME states.

    python build/build_ranking_examples.py --task movie --split train --states-per-episode 4 --sets-per-state 1 --seed 0 \
        --out data/source/movie/train.jsonl [--n-episodes 10] [--include-teacher-action]"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from adapters import get_adapter  # noqa: E402
from s3b_common import (CONTRAST_TOL, K, LETTERS, assert_no_label_in_prompt, make_example, prompt_template_sha256, quantile_turns,  # noqa: E402
                    rng_for, sha256_file, write_jsonl)


def build_states_from_dialogue(ad, dlg, n_states):
    """Eligible decision turns of one dialogue (state before the turn's action, >= K legal actions) at the quantile rule."""
    public = dlg["public"]
    state = ad.new_state(public)
    per_turn = []                                   # (turn_index, history_pairs, legal, teacher_action)
    history = []
    for t, (action, fb) in enumerate(dlg["turns"]):
        legal = ad.legal(state)
        if len(legal) >= K:
            per_turn.append((t, list(history), legal, action))
        if fb is None:                              # last word turn without feedback: no further state
            break
        history.append((ad.payload(public, action), ad.feedback_str(public, action, fb)))
        ad.observe(state, action, fb)
    chosen = quantile_turns(len(per_turn), n_states)
    return [per_turn[i] for i in chosen]


def rebuild_state(ad, dlg, turn_index):
    state = ad.new_state(dlg["public"])
    for action, fb in dlg["turns"][:turn_index]:
        ad.observe(state, action, fb)
    return state


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["circuit", "movie", "word"])
    ap.add_argument("--split", required=True, choices=["train", "val"])
    ap.add_argument("--states-per-episode", type=int, default=4, dest="n_states")
    ap.add_argument("--sets-per-state", type=int, default=1, dest="n_sets")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-episodes", type=int, default=None, dest="n_eps", help="smoke: first N dialogues")
    ap.add_argument("--include-teacher-action", action="store_true", dest="teacher")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    t0 = time.time()
    ad = get_adapter(args.task)
    dlgs = ad.load_dialogues(args.split, args.n_eps)
    variant = "teacher_in_set" if args.teacher else "random_set"
    rows, n_states_total, n_low = [], 0, 0
    for dlg in dlgs:
        states = build_states_from_dialogue(ad, dlg, args.n_states)
        task_text = ad.task_text(dlg["public"])
        for (t, hist, legal, t_action) in states:
            state = rebuild_state(ad, dlg, t)
            n_states_total += 1
            for s in range(args.n_sets):
                rng = rng_for(args.seed, args.task, args.split, variant, dlg["episode_id"], t, s)
                pool = [a for a in legal if a != t_action] if args.teacher else list(legal)
                idx = rng.choice(len(pool), size=K - (1 if args.teacher else 0), replace=False)
                cands = [pool[i] for i in idx] + ([t_action] if args.teacher else [])
                eig = ad.eig(state, cands)
                perm = rng.permutation(K)                                   # order independent of EIG (plan section 10)
                cands = [cands[i] for i in perm]
                eig = [float(eig[i]) for i in perm]
                ex = make_example(args.task, args.split, dlg["episode_id"], t, s, "teacher_dialogue", task_text, hist,
                                  [ad.payload(dlg["public"], a) for a in cands], cands, eig, len(legal), args.seed,
                                  teacher_action_key=t_action, extra={"variant": variant})
                assert_no_label_in_prompt(ex)
                n_low += ex["low_contrast"]
                rows.append(ex)
    sha = write_jsonl(args.out, rows)
    pos = {L: 0 for L in LETTERS}
    for r in rows:
        pos[r["hard_target"]] += 1
    man = {"task": args.task, "split": args.split, "variant": variant, "n_dialogues": len(dlgs), "n_states": n_states_total, "n_examples": len(rows),
           "n_low_contrast": n_low, "contrast_tol": CONTRAST_TOL, "states_per_episode": args.n_states, "sets_per_state": args.n_sets, "K": K, "seed": args.seed,
           "hard_target_position_counts": pos, "eig_min": float(min(min(r["eig_raw"]) for r in rows)) if rows else None,
           "eig_max": float(max(max(r["eig_raw"]) for r in rows)) if rows else None, "eig_mean": float(np.mean([np.mean(r["eig_raw"]) for r in rows])) if rows else None,
           "eig_spread_mean": float(np.mean([r["eig_spread"] for r in rows])) if rows else None,
           "teacher_action_in_set_rate": float(np.mean([r["teacher_action_id"] is not None for r in rows])) if rows else None,
           "teacher_action_is_reference_optimal_rate": (float(np.mean([r["teacher_action_id"] in r["optimal_ids"] for r in rows if r["teacher_action_id"] is not None]))
                                                        if any(r["teacher_action_id"] is not None for r in rows) else None),
           "prompt_template_sha256": prompt_template_sha256(), "out": os.path.abspath(args.out), "sha256": sha,
           "source_file": (os.path.abspath(__import__("adapters").SUBSETS[args.task]) if args.split == "train" else __import__("adapters").VAL_FILES[args.task]),
           "source_sha256": sha256_file(__import__("adapters").SUBSETS[args.task] if args.split == "train" else __import__("adapters").VAL_FILES[args.task]),
           "reference_method": rows[0]["reference_method"] if rows else None, "build_seconds": time.time() - t0,
           "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with open(os.path.splitext(args.out)[0] + ".manifest.json", "w") as f:
        json.dump(man, f, indent=1)
    print(json.dumps({k: v for k, v in man.items() if k not in ("out", "source_file")}, indent=None), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
