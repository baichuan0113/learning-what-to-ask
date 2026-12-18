"""Insert the generated Section 2.3 into the paper draft and update the Stage-1 prose (plan section 26).

    python stage1_word_guess/update_paper_tex.py --tex ~/paper_distilliation/elbo_distillation_research_plan_1.2.tex \
        --section results/word_guess/section_2_3_word_guess.tex --summary results/word_guess/summary

A backup <tex>.bak_<UTC> is written first.  The subsection goes after the circuit-decoding subsection (before the
"Across both benchmarks" closing sentence).  The intro sentence becomes "three MTP benchmarks ..." and the closing
sentence "Across all three benchmarks ..." ONLY if the summary supports Random > ELBO+EIG ~ Exact (else the intro is
updated to mention the third task and the closing sentence is left with a TODO comment).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

OLD_INTRO = """We first show that ELBO + EIG is a reasonable teacher on two MTP
(\\emph{multi-turn puzzles}) benchmarks with different latent state:
a \\textbf{continuous} preference vector (movie recommendation) and a
\\textbf{discrete} truth table (circuit decoding)."""
NEW_INTRO = """We first show that ELBO + EIG is a reasonable teacher on three MTP
(\\emph{multi-turn puzzles}) benchmarks spanning distinct latent-state
structures: a \\textbf{continuous} preference vector (movie recommendation),
a \\textbf{structured binary} truth table (circuit decoding), and a
\\textbf{finite symbolic} hypothesis space (word guess)."""
OLD_CLOSE = """Across both benchmarks the picture is the same:
$\\text{Random}<\\text{ELBO+EIG}\\approx\\text{exact/particle Bayes}$, with a
compact belief state that we can distill."""
NEW_CLOSE = """Across all three benchmarks the same qualitative picture holds:
$\\text{Random}<\\text{ELBO+EIG}\\approx\\text{exact/particle Bayes}$, while
ELBO maintains a compact belief state suitable for subsequent distillation.
(For word guess the 40-state categorical family is expressive enough to
match the exact posterior; that task demonstrates cross-domain consistency
of the active-inference recipe, not an advantage of approximation over exact
inference.)"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", required=True)
    ap.add_argument("--section", required=True)
    ap.add_argument("--summary", required=True)
    args = ap.parse_args(argv)
    with open(args.summary + "/summary.json") as f:
        s = json.load(f)
    pr, px = s["paired"]["random_minus_elbo_eig"], s["paired"]["elbo_eig_minus_exact"]
    supported = pr["diff_ci95_paired_bootstrap"][0] > 0 and abs(px["mean_diff"]) <= 0.25
    tex = open(args.tex).read()
    section = open(args.section).read().rstrip("\n") + "\n\n"
    if "\\subsection{Word guess (finite symbolic latent state)}" in tex:
        raise SystemExit("STOP: the tex already contains the word-guess subsection")
    assert tex.count(OLD_INTRO) == 1, "intro sentence not found verbatim"
    assert tex.count(OLD_CLOSE) == 1, "closing sentence not found verbatim"
    backup = f"{args.tex}.bak_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    shutil.copy(args.tex, backup)
    tex = tex.replace(OLD_INTRO, NEW_INTRO)
    if supported:
        tex = tex.replace(OLD_CLOSE, section + NEW_CLOSE)
    else:
        tex = tex.replace(OLD_CLOSE, section + "% TODO: the word-guess ordering does not support 'all three benchmarks'; closing sentence left unchanged\n" + OLD_CLOSE)
    with open(args.tex, "w") as f:
        f.write(tex)
    print(f"tex updated (ordering supported: {supported}); backup {backup}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
