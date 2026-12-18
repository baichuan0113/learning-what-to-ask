"""Render the comparison figures from evaluation/results.json.

Usage:  .venv/bin/python evaluation/make_figures.py

Writes evaluation/figs/{convergence,final_metrics,turns_to_target,speed_quality,
cosine}.png and prints the headline table that result.md embeds.
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "figs")

# Display order, labels, colors.
ORDER = ["ours", "pabbo_official", "logistic", "mean_of_liked"]
LABEL = {"ours": "Ours (active EIG)", "pabbo_official": "PABBO (official, ICLR'25)",
         "logistic": "Logistic MAP", "mean_of_liked": "Mean-of-liked"}
COLOR = {"ours": "#d62728", "pabbo_official": "#9467bd",
         "logistic": "#ff7f0e", "mean_of_liked": "#7f7f7f"}


def main():
    res = json.load(open(os.path.join(HERE, "results.json")))
    comp = res["competitors"]
    # Merge the official-PABBO results (trained via the upstream repo in an
    # isolated env; see PABBO_OFFICIAL_HOWTO.md) if its json is present.
    official = os.path.join(HERE, "pabbo_official.json")
    if os.path.exists(official):
        comp["pabbo_official"] = json.load(open(official))
    names = [n for n in ORDER if n in comp]
    os.makedirs(FIGS, exist_ok=True)

    # --- 1. Convergence: NDCG@10 vs turn ----------------------------------
    plt.figure(figsize=(7, 4.5))
    for n in names:
        y = comp[n]["traj_mean"]["ndcg10"]
        x = range(len(y))
        plt.plot(x, y, marker="o", ms=3, lw=2, color=COLOR[n], label=LABEL[n])
    plt.axhline(0.9, ls="--", c="k", lw=0.8, alpha=0.5, label="target 0.9")
    plt.xlabel("dialogue turn"); plt.ylabel("NDCG@10 (unseen pool)")
    plt.title("Convergence on held-out mt_puzzles")
    plt.legend(fontsize=8); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "convergence.png"), dpi=130); plt.close()

    # --- 2. Final-turn NDCG@10 and regret (bars + CI) ---------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, metric, ttl in [(axes[0], "ndcg10", "Final NDCG@10 (higher better)"),
                            (axes[1], "regret", "Final regret (lower better)")]:
        vals = [comp[n]["final"][metric]["mean"] for n in names]
        errs = [comp[n]["final"][metric]["ci95"] for n in names]
        ax.bar(range(len(names)), vals, yerr=errs, capsize=4,
               color=[COLOR[n] for n in names])
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([LABEL[n] for n in names], rotation=25, ha="right", fontsize=8)
        ax.set_title(ttl); ax.grid(alpha=0.3, axis="y")
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "final_metrics.png"), dpi=130); plt.close()

    # --- 3. Sample efficiency: median turns to NDCG@10 >= 0.9 -------------
    plt.figure(figsize=(7, 4.2))
    med = [comp[n]["turns_to_target"]["median"] for n in names]
    plt.bar(range(len(names)), med, color=[COLOR[n] for n in names])
    plt.xticks(range(len(names)), [LABEL[n] for n in names], rotation=25, ha="right", fontsize=8)
    plt.ylabel("median turns to NDCG@10 ≥ 0.9")
    plt.title("Sample efficiency (lower = fewer turns)")
    plt.grid(alpha=0.3, axis="y")
    for i, v in enumerate(med):
        plt.text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "turns_to_target.png"), dpi=130); plt.close()

    # --- 4. Speed vs quality Pareto (latency log-x) -----------------------
    plt.figure(figsize=(7, 4.5))
    for n in names:
        x = max(comp[n]["observe_ms"]["mean"], 1e-3)
        y = comp[n]["final"]["ndcg10"]["mean"]
        plt.scatter(x, y, s=90, color=COLOR[n], zorder=3)
        plt.annotate(LABEL[n], (x, y), fontsize=8,
                     xytext=(6, 4), textcoords="offset points")
    plt.xscale("log")
    plt.xlabel("observe time per turn (ms, log scale)")
    plt.ylabel("final NDCG@10")
    plt.title("Quality vs. per-turn cost")
    plt.grid(alpha=0.3, which="both"); plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "speed_quality.png"), dpi=130); plt.close()

    # --- 5. Direction recovery: cos(mu, theta*) vs turn + final bars ------
    # Only competitors that expose theta_hat() carry a cosine (PABBO's
    # non-parametric surrogate has no explicit theta -> filtered out).
    import math
    cos_names = [n for n in names
                 if "cos" in comp[n]["traj_mean"]
                 and not math.isnan(comp[n]["final"]["cos"]["mean"])]
    if cos_names:
        fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.4))
        # left: convergence of cos over the dialogue
        for n in cos_names:
            y = comp[n]["traj_mean"]["cos"]
            axL.plot(range(len(y)), y, marker="o", ms=3, lw=2,
                     color=COLOR[n], label=LABEL[n])
        axL.set_xlabel("dialogue turn")
        axL.set_ylabel(r"cos($\mu$, $\theta^*$)")
        axL.set_title("Direction recovery vs. turn")
        axL.set_ylim(0, 1); axL.legend(fontsize=8); axL.grid(alpha=0.3)
        # right: final-turn cosine bars with 95% CI
        vals = [comp[n]["final"]["cos"]["mean"] for n in cos_names]
        errs = [comp[n]["final"]["cos"]["ci95"] for n in cos_names]
        axR.bar(range(len(cos_names)), vals, yerr=errs, capsize=4,
                color=[COLOR[n] for n in cos_names])
        axR.set_xticks(range(len(cos_names)))
        axR.set_xticklabels([LABEL[n] for n in cos_names], rotation=25,
                            ha="right", fontsize=8)
        axR.set_title(r"Final cos($\mu$, $\theta^*$) (higher better)")
        axR.set_ylim(0, 1); axR.grid(alpha=0.3, axis="y")
        for i, v in enumerate(vals):
            axR.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(FIGS, "cosine.png"), dpi=130); plt.close()

    # --- headline table (printed; pasted into result.md) ------------------
    print(f"\n{'competitor':<22}{'NDCG@10':>16}{'regret':>14}{'cos(mu,th*)':>13}"
          f"{'turns→0.9(med)':>16}{'observe ms':>12}")
    for n in names:
        f = comp[n]["final"]
        cos = f["cos"]["mean"] if "cos" in f else float("nan")
        print(f"{LABEL[n]:<22}"
              f"{f['ndcg10']['mean']:.3f}±{f['ndcg10']['ci95']:.3f}".rjust(16)
              + f"{f['regret']['mean']:.3f}".rjust(14)
              + (f"{cos:.3f}" if cos == cos else "n/a").rjust(13)
              + f"{comp[n]['turns_to_target']['median']:.0f}".rjust(16)
              + f"{comp[n]['observe_ms']['mean']:.2f}".rjust(12))
    print(f"\nFigures -> {FIGS}/")


if __name__ == "__main__":
    main()
