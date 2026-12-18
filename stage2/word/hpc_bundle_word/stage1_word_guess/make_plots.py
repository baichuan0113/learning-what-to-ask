"""Cumulative solve curves S(k) = P(T_solve <= k) for the three methods (plan section 16) -> solve_curve.pdf/png.

    python stage1_word_guess/make_plots.py --summary results/word_guess/summary --out results/word_guess/figures
"""

from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from aggregate import DISPLAY  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with open(os.path.join(args.summary, "summary.json")) as f:
        s = json.load(f)
    os.makedirs(args.out, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    # exact Bayes drawn first as a thick grey band so an identical ELBO + EIG curve (blue, thinner) stays visible on top
    styles = {"exact_eig": ("0.6", "-", 4.0, 1), "elbo_eig": ("C0", "-", 1.6, 3), "elbo_random": ("C3", "--", 1.8, 2)}
    for m in sorted(s["methods"], key=lambda k: styles.get(k, ("C2", "-", 1.8, 2))[3]):
        c = s["solve_curve"][m]
        col, ls, lw, z = styles.get(m, ("C2", "-", 1.8, 2))
        ax.step(range(1, len(c) + 1), c, where="post", color=col, ls=ls, lw=lw, zorder=z,
                label=f"{DISPLAY[m]} (mean {s['per_method'][m]['mean_attempts']:.2f})")
    ax.set_xlabel("attempts k")
    ax.set_ylabel("P(solved within k attempts)")
    ax.set_xlim(1, 40)
    ax.set_ylim(0, 1.02)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 3, 5, 10, 20, 40])
    ax.set_xticklabels([1, 2, 3, 5, 10, 20, 40])
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("MTP Word Guess, 400 official episodes")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out, f"solve_curve.{ext}"), dpi=200)
    print("wrote", os.path.join(args.out, "solve_curve.{pdf,png}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
