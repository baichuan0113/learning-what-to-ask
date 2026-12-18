#!/usr/bin/env python
"""Paired statistics for the Word Guess seed-1 re-decoding diagnostic (rebuttal revision, 2026-11-16).

Reads only existing output files:
  * the constrained-attempt diagnostic comparison (per-row official vs re-decoded results of the seed-1
    belief-scratchpad student on the first 100 official rows), and
  * the per-episode official outputs of the seed-1 action-only student on the same rows.
Computes, on identical episodes, with the word evaluator's own bootstrap / McNemar / Wilcoxon helpers:
  (1) re-decoded B minus official B (attempts, Success@3),
  (2) re-decoded B minus unconstrained A,
  (3) official B minus unconstrained A (check against the evaluator's paired_comparison.json).
Writes stage2/rebuttal/results/word_seed1_redecode_paired.{json,md}.  Nothing is modified.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

WORD = "/path/to/REPO_ROOT/stage2/word/hpc_bundle_word"
sys.path.insert(0, os.path.join(WORD, "evaluation", "official"))
from metrics import bootstrap_ci, mcnemar_exact, wilcoxon_attempts  # noqa: E402

DIAG = os.path.join(WORD, "outputs/stage2_word/diag_constrained_attempt/rebuttal_official100_llama31_8b_seed1",
                    "elbo_eig_student_v2_seed1/comparison.json")
EVAL = os.path.join(WORD, "outputs/stage2_word/eval_rebuttal_official100_llama31_8b_seed1")
A_EPISODES = os.path.join(EVAL, "elbo_eig_action_only_student_seed1", "episodes")
OUT = "/path/to/REPO_ROOT/stage2/rebuttal/results/word_seed1_redecode_paired"


def load_a() -> dict:
    out = {}
    for f in sorted(os.listdir(A_EPISODES)):
        if not f.endswith(".json"):
            continue
        d = json.load(open(os.path.join(A_EPISODES, f)))
        out[int(d["row_idx"])] = {"attempts": float(d["attempts"]), "s3": bool(d["success_at"]["3"]),
                                  "solved": bool(d["solved"])}
    return out


def contrast(name: str, b: list, a: list) -> dict:
    """b, a: lists of dicts with attempts and s3, aligned by row."""
    assert len(a) == len(b) == 100
    d_att = [x["attempts"] - y["attempts"] for x, y in zip(b, a)]
    d_s3 = [float(x["s3"]) - float(y["s3"]) for x, y in zip(b, a)]
    b_only = sum(1 for x, y in zip(b, a) if x["s3"] and not y["s3"])
    a_only = sum(1 for x, y in zip(b, a) if y["s3"] and not x["s3"])
    return {
        "name": name,
        "n": len(a),
        "attempts": {"mean_b": float(np.mean([x["attempts"] for x in b])),
                     "mean_a": float(np.mean([y["attempts"] for y in a])),
                     "diff_b_minus_a": float(np.mean(d_att)),
                     "bootstrap": bootstrap_ci(d_att),
                     "b_fewer": int(sum(1 for v in d_att if v < 0)), "b_more": int(sum(1 for v in d_att if v > 0)),
                     "tie": int(sum(1 for v in d_att if v == 0)),
                     "wilcoxon": wilcoxon_attempts(d_att)},
        "success_at_3": {"rate_b": float(np.mean([x["s3"] for x in b])),
                         "rate_a": float(np.mean([y["s3"] for y in a])),
                         "diff_b_minus_a": float(np.mean(d_s3)),
                         "bootstrap": bootstrap_ci(d_s3),
                         "discordant_b_only": b_only, "discordant_a_only": a_only,
                         "mcnemar": mcnemar_exact(b_only, a_only)},
        "solved": {"b": int(sum(x["solved"] for x in b)), "a": int(sum(y["solved"] for y in a))},
    }


def main() -> None:
    diag = json.load(open(DIAG))
    rows = sorted(diag["rows"], key=lambda r: int(r["row_idx"]))
    a_map = load_a()
    official_b = [{"attempts": float(r["official"]["attempts"]), "s3": bool(r["official"]["success_at_3"]),
                   "solved": bool(r["official"]["solved"])} for r in rows]
    redecoded_b = [{"attempts": float(r["constrained"]["attempts"]), "s3": bool(r["constrained"]["success_at_3"]),
                    "solved": bool(r["constrained"]["solved"])} for r in rows]
    a = [a_map[int(r["row_idx"])] for r in rows]
    res = {
        "sources": {"diagnostic_comparison": DIAG, "action_only_episodes": A_EPISODES,
                    "evaluator_paired_comparison": os.path.join(EVAL, "paired_comparison.json")},
        "contrasts": [
            contrast("re-decoded B minus official B (seed-1 scratchpad student)", redecoded_b, official_b),
            contrast("re-decoded B minus unconstrained A (seed 1)", redecoded_b, a),
            contrast("official B minus unconstrained A (seed 1; check)", official_b, a),
        ],
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT + ".json", "w"), indent=1)
    lines = ["# Word Guess seed 1: paired statistics of the re-decoding diagnostic (first 100 official rows)", "",
             "| Contrast | attempts: mean b / mean a | diff [95% CI] | b fewer / more / tie | Wilcoxon p | "
             "Success@3: b / a | diff [95% CI] | discordant b only / a only | McNemar p |", "|---" * 9 + "|"]
    for c in res["contrasts"]:
        at, s3 = c["attempts"], c["success_at_3"]
        bo = at["bootstrap"]; bs = s3["bootstrap"]
        lo = bo.get("ci_low", bo.get("low")); hi = bo.get("ci_high", bo.get("high"))
        lo3 = bs.get("ci_low", bs.get("low")); hi3 = bs.get("ci_high", bs.get("high"))
        lines.append(f"| {c['name']} | {at['mean_b']:.2f} / {at['mean_a']:.2f} | {at['diff_b_minus_a']:+.2f} "
                     f"[{lo:+.2f}, {hi:+.2f}] | {at['b_fewer']} / {at['b_more']} / {at['tie']} | "
                     f"{at['wilcoxon'].get('p_value', float('nan')):.2g} | {s3['rate_b']:.2f} / {s3['rate_a']:.2f} | "
                     f"{s3['diff_b_minus_a']:+.2f} [{lo3:+.2f}, {hi3:+.2f}] | {s3['discordant_b_only']} / "
                     f"{s3['discordant_a_only']} | {s3['mcnemar'].get('p_value', float('nan')):.2g} |")
    open(OUT + ".md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
