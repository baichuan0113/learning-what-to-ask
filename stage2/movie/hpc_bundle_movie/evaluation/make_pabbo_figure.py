"""Two-model presentation figure: Ours (amortized) vs official PABBO only.

Reads evaluation/results.json (ours) + evaluation/pabbo_official.json (PABBO) and
renders a compact 2-panel chart -> experiments/fig_pabbo_vs_ours.png:
  left  : NDCG@10 vs. dialogue turn
  right : direction recovery cos(mu, theta*) vs. turn
Used by the "Experiments" section of evaluation.tex.

Usage:  PYTHONPATH="$PWD:$PWD/evaluation" .venv/bin/python evaluation/make_pabbo_figure.py
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "experiments", "fig_pabbo_vs_ours.png")

MODELS = [
    ("Ours (amortized + active EIG)", "#d62728",
     json.load(open(os.path.join(HERE, "results.json")))["competitors"]["ours"]),
    ("PABBO (official, ICLR'25)", "#9467bd",
     json.load(open(os.path.join(HERE, "pabbo_official.json")))),
]


def main():
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.3))
    for label, color, d in MODELS:
        y_ndcg = d["traj_mean"]["ndcg10"]
        y_cos = d["traj_mean"]["cos"]
        x = range(len(y_ndcg))
        axL.plot(x, y_ndcg, marker="o", ms=3, lw=2, color=color, label=label)
        axR.plot(x, y_cos, marker="o", ms=3, lw=2, color=color, label=label)

    axL.axhline(0.9, ls="--", c="k", lw=0.8, alpha=0.5, label="target 0.9")
    axL.set_xlabel("dialogue turn"); axL.set_ylabel("NDCG@10 (unseen pool)")
    axL.set_title("Ranking quality vs. turn")
    axL.legend(fontsize=8); axL.grid(alpha=0.3)

    axR.set_xlabel("dialogue turn"); axR.set_ylabel(r"cos($\mu$, $\theta^*$)")
    axR.set_title("Direction recovery vs. turn")
    axR.set_ylim(0, 1); axR.legend(fontsize=8); axR.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT, dpi=130); plt.close()
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
