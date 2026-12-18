"""Paper-ready Section 2.3 (plan section 25) from summary.json -- real numbers only; the interpretation sentence is
emitted only if the observed ordering supports it (Random > ELBO+EIG ≈ Exact on attempts).

    python stage1_word_guess/make_section_tex.py --summary results/word_guess/summary --out results/word_guess/section_2_3_word_guess.tex
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

CLOSE_TRACK_MAX_DIFF = 0.25          # attempts: ELBO+EIG counts as "closely tracking" exact Bayes within this paired mean difference


def fmt(x, d=2):
    return f"{x:.{d}f}"


def render(s: dict, extra: dict) -> str:
    pm = s["per_method"]
    e, r, x = pm["elbo_eig"], pm["elbo_random"], pm["exact_eig"]
    pr = s["paired"]["random_minus_elbo_eig"]
    px = s["paired"]["elbo_eig_minus_exact"]
    eig_beats_random = pr["diff_ci95_paired_bootstrap"][0] > 0
    close = abs(px["mean_diff"]) <= CLOSE_TRACK_MAX_DIFF
    n_seeds = r["n_seeds"]
    L = [r"\subsection{Word guess (finite symbolic latent state)}", "",
         r"\paragraph{Task.}",
         r"We evaluate on all 400 official MTP \texttt{word\_guess} episodes (10 vocabularies $\times$ 40 secret words).",
         r"Each episode provides a vocabulary of 40 five-letter words and hides one word as the secret.  At each turn the",
         r"agent guesses one vocabulary word and receives deterministic Wordle-style grey/yellow/green feedback",
         r"(at most $3^5=243$ patterns).  The official interaction limit is 40 turns, but the objective is to identify the",
         r"secret in as few attempts as possible.", "",
         r"\paragraph{Belief and likelihood.}",
         r"The hidden state is a categorical variable over the 40 candidate words, $\theta\in\{1,\ldots,40\}$, with a",
         r"uniform prior.  ELBO models maintain $q_t(\theta)=\mathrm{Cat}(\pi_t)$ and optimise the sequential ELBO",
         r"($\beta=1$, Adam, exact expectation over the 40 hypotheses) under an $\epsilon$-smoothed deterministic Wordle",
         rf"likelihood ($\epsilon=10^{{{int(round(np.log10(extra['epsilon'])))}}}$, $p_\epsilon(y\mid\theta,a)=1-\epsilon$ if $y=f(a,\theta)$, else $\epsilon/242$).",
         r"Exact Bayes instead hard-filters hypotheses inconsistent with the observed feedback.  For a candidate guess,",
         r"EIG is the entropy of its predictive feedback partition (up to the constant smoothing term for ELBO).", "",
         r"\paragraph{Policies.}",
         r"ELBO + Random uses the same variational posterior but guesses an unguessed vocabulary word uniformly at random;",
         r"ELBO + EIG guesses the word with maximum expected information gain over all unguessed words (ties broken by",
         r"posterior probability, then vocabulary order); Exact Bayes + EIG uses the exact categorical posterior as a",
         rf"strong reference.  All methods commit to the MAP word once its posterior exceeds {extra['commit_threshold']}.",
         rf"Deterministic methods are run once; ELBO + Random is averaged over {n_seeds} paired seeds per episode.", "",
         rf"\paragraph{{Results on the 400 official rows}} (episode-level mean $\pm$ SEM; unsolved episodes count 40 attempts).", "",
         r"\begin{center}", r"\small", r"\begin{tabular}{lccc}", r"\toprule",
         r"Metric & ELBO + EIG & ELBO + Random & Exact Bayes + EIG \\", r"\midrule",
         rf"Mean attempts $\downarrow$ & ${fmt(e['mean_attempts'])}\pm{fmt(e['sem_attempts'])}$ & ${fmt(r['mean_attempts'])}\pm{fmt(r['sem_attempts'])}$ & ${fmt(x['mean_attempts'])}\pm{fmt(x['sem_attempts'])}$ \\",
         rf"Median attempts $\downarrow$ & ${fmt(e['median_attempts'], 1)}$ & ${fmt(r['median_attempts'], 1)}$ & ${fmt(x['median_attempts'], 1)}$ \\",
         rf"Success@3 $\uparrow$ & ${fmt(e['success@3'])}$ & ${fmt(r['success@3'])}$ & ${fmt(x['success@3'])}$ \\",
         rf"Success@5 $\uparrow$ & ${fmt(e['success@5'])}$ & ${fmt(r['success@5'])}$ & ${fmt(x['success@5'])}$ \\",
         rf"Success@40 $\uparrow$ & ${fmt(e['success@40'])}$ & ${fmt(r['success@40'])}$ & ${fmt(x['success@40'])}$ \\",
         r"\bottomrule", r"\end{tabular}", r"\end{center}", "",
         rf"Paired over episodes, ELBO + EIG saves ${pr['mean_diff']:.2f}$ attempts per episode relative to ELBO + Random",
         rf"(95\% paired-bootstrap CI $[{pr['diff_ci95_paired_bootstrap'][0]:.2f}, {pr['diff_ci95_paired_bootstrap'][1]:.2f}]$"
         + (rf", Wilcoxon $p={pr['wilcoxon']['p_value']:.1e}$" if pr["wilcoxon"]["p_value"] is not None else "") + r"),",
         rf"and differs from Exact Bayes + EIG by ${px['mean_diff']:+.2f}$ attempts",
         rf"(CI $[{px['diff_ci95_paired_bootstrap'][0]:.2f}, {px['diff_ci95_paired_bootstrap'][1]:.2f}]$).",
         rf"The MTP normalised-attempt scorer is not published; we report raw attempts.", ""]
    if eig_beats_random and close:
        L += [r"\paragraph{Interpretation.}",
              r"ELBO + EIG reduces the number of guesses relative to ELBO + Random and closely tracks the exact Bayesian",
              r"EIG policy, extending the Stage-1 pattern to a finite symbolic latent space.  Because the 40-state categorical",
              r"family can represent the exact posterior, this task demonstrates cross-domain consistency of the",
              r"active-inference recipe, not an advantage of approximation over exact inference.", ""]
    else:
        L += [r"% Interpretation sentence withheld: the observed ordering does not support ``Random > ELBO+EIG approx Exact''",
              rf"% (EIG beats Random: {eig_beats_random}; |ELBO-Exact| <= {CLOSE_TRACK_MAX_DIFF}: {close}).  Diagnose before writing.", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epsilon", type=float, default=1e-6)
    ap.add_argument("--commit-threshold", type=float, default=0.999, dest="commit_threshold")
    args = ap.parse_args(argv)
    with open(os.path.join(args.summary, "summary.json")) as f:
        s = json.load(f)
    txt = render(s, {"epsilon": args.epsilon, "commit_threshold": args.commit_threshold})
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        f.write(txt)
    print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
