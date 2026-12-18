# Results: Latent Preference Inference on `mt_puzzles/movie_recommendation`

Companion to [`EXPERIMENT.md`](EXPERIMENT.md). All numbers were produced by
[`run_experiment.py`](run_experiment.py) (raw per-run data in `results.json`,
~9 MB) and plotted by [`make_figures.py`](make_figures.py). Run date: 2026-06-12.

**TL;DR** — The inference engine recovers real, externally-defined preferences:
from a cold prior (NDCG@10 = 0.58) it reaches **0.914 NDCG@10** on a held-out
40-movie pool after 12 turns of feedback on a disjoint 20-movie pool. The
**active (EIG) policy dominates random querying at every turn** and reaches the
0.9 NDCG@10 target in a **median 5 turns vs 9** (mean 6.2 vs 8.5). The most
interesting nuance: on identical (randomly collected) data a plain logistic MAP
point estimate slightly *out-ranks* the variational posterior — the Bayesian
machinery earns its keep **through the posterior's ability to drive active
querying**, not through raw estimation accuracy.

---

## 1. Setup actually run

| | |
|---|---|
| Dataset | `arianhosseini/mt_puzzles` config `movie_recommendation`, `test` split |
| Headline scale | **150 users × 3 seeds = 450 dialogues per policy** |
| Ablation scale | 60 users × 2 seeds = 120 dialogues per policy |
| Turns | 12 (+ turn 0 = prior), feedback only on the 20 *seen* movies |
| Evaluation | every metric computed on the held-out 40 *unseen* movies |
| Item features | native 8-dim attribute vectors, z-scored per row (LMEmbedder bypassed) |
| Model | `LatentPreferenceModel(dim=8, prior_var=1.0)`, ELBO: 50 steps, lr 5e-2, 16 MC samples |
| Active policy | exhaustive EIG over all 190 pairs + 200 sampled choice-of-4 sets, 64 posterior samples |
| User simulator | model's own likelihoods at temperature τ = 0.1 (well-specified up to a scale factor) |
| Runtime | ~17 min total on CPU |

Policies: **active (EIG)**, **random**, **prior-only** (floor), plus two
non-Bayesian estimators computed **on the random policy's own feedback stream**
(so they isolate inference quality from query quality): **mean-of-liked** and
**logistic MAP** (L2-regularized, listwise choices expanded to pairwise wins).

---

## 2. Headline result: convergence on the unseen pool

![convergence](figs/fig_convergence.png)

### Final turn (t = 12), mean ± 95% CI over 450 dialogues

| policy | NDCG@10 | NDCG@5 | top-1 | regret | rank-best (of 40) | Spearman | Kendall | cos(μ, θ*) |
|---|---|---|---|---|---|---|---|---|
| **active (EIG)** | **0.914 ± 0.006** | **0.908 ± 0.007** | **0.427 ± 0.046** | **0.090 ± 0.011** | **4.06 ± 0.44** | **0.758 ± 0.013** | **0.586 ± 0.013** | 0.524 ± 0.011 |
| random | 0.884 ± 0.007 | 0.874 ± 0.008 | 0.304 ± 0.043 | 0.133 ± 0.013 | 5.47 ± 0.55 | 0.688 ± 0.016 | 0.518 ± 0.014 | 0.529 ± 0.013 |
| logistic MAP | 0.896 ± 0.007 | 0.887 ± 0.008 | 0.356 ± 0.044 | 0.116 ± 0.013 | 4.93 ± 0.52 | 0.717 ± 0.015 | 0.546 ± 0.014 | n/a |
| mean-of-liked | 0.812 ± 0.010 | 0.798 ± 0.011 | 0.180 ± 0.035 | 0.216 ± 0.017 | 9.35 ± 0.87 | 0.510 ± 0.022 | 0.372 ± 0.017 | n/a |
| prior only | 0.580 ± 0.009 | 0.538 ± 0.012 | 0.047 ± 0.019 | 0.511 ± 0.024 | 19.25 ± 1.09 | 0.007 ± 0.013 | 0.000 ± 0.000 | n/a |

Notes:
- Active leads random on **every** ranking metric, with non-overlapping 95% CIs
  on NDCG@10 from **turn 1 onward** (0.763 ± 0.010 vs 0.718 ± 0.012).
- **Paired comparison** (same user, same seed): final NDCG@10 advantage of
  active over random is **+0.031 ± 0.007**; active ≥ random in 68% of dialogues.
- Normalized regret of the top recommendation falls from 0.51 (prior) to
  **0.09** — following the active system's #1 pick costs the user 9% of the
  best-to-worst utility spread; random leaves 48% more regret on the table.
- Top-1 of 40 is hard (chance 2.5%): active hits 42.7%, and its mean rank of
  the true-best item is ~4 of 40.

### Sample efficiency: turns to reach NDCG@10 ≥ 0.9

![turns-to-target](figs/fig_turns_to_target.png)

| policy | mean turns (13 = never) | median | never reached (12 turns) |
|---|---|---|---|
| **active (EIG)** | **6.19 ± 0.40** | **5** | **21%** |
| random | 8.49 ± 0.40 | 9 | 38% |
| logistic MAP | 7.90 ± 0.39 | 8 | 28% |
| mean-of-liked | 9.70 ± 0.41 | 13 | 58% |

Active needs **27% fewer turns in the mean and 44% fewer in the median** than
random, and nearly halves the fraction of users never reaching the target.

### Per-turn NDCG@10 (mean ± 95% CI)

| turn | active (EIG) | random | logistic MAP | mean-of-liked |
|---|---|---|---|---|
| 0 | 0.580 ± 0.009 | 0.580 ± 0.009 | 0.580 ± 0.009 | 0.580 ± 0.009 |
| 1 | 0.763 ± 0.010 | 0.718 ± 0.012 | 0.717 ± 0.012 | 0.696 ± 0.013 |
| 2 | 0.807 ± 0.011 | 0.768 ± 0.010 | 0.765 ± 0.011 | 0.726 ± 0.013 |
| 3 | 0.839 ± 0.009 | 0.793 ± 0.010 | 0.793 ± 0.010 | 0.744 ± 0.012 |
| 4 | 0.860 ± 0.008 | 0.812 ± 0.009 | 0.813 ± 0.009 | 0.754 ± 0.012 |
| 6 | 0.886 ± 0.007 | 0.838 ± 0.009 | 0.841 ± 0.009 | 0.780 ± 0.011 |
| 8 | 0.899 ± 0.006 | 0.861 ± 0.007 | 0.866 ± 0.008 | 0.796 ± 0.010 |
| 10 | 0.908 ± 0.006 | 0.873 ± 0.007 | 0.880 ± 0.007 | 0.805 ± 0.010 |
| 12 | 0.914 ± 0.006 | 0.884 ± 0.007 | 0.896 ± 0.007 | 0.812 ± 0.010 |

**The Bayesian-value nuance.** Random (variational posterior) and logistic MAP
consume *identical* feedback, yet logistic MAP edges out the posterior mean as
a ranker at every late turn (0.896 vs 0.884 at t=12). The variational
machinery's measurable contribution is therefore the **uncertainty estimate
that powers EIG query selection** (+0.030 NDCG@10, −44% median turns), not a
better point estimate. Mean-of-liked, which ignores the *rejected* items,
trails badly — the contrastive information in choices carries most of the
signal.

### Direction recovery vs. ranking quality

Cosine(μ, θ*) climbs steadily but plateaus around **0.52** for both policies
— well short of full direction recovery — while NDCG@10 exceeds 0.9. Ranking
40 items well does not require pinning down all 8 preference dimensions: the
posterior concentrates on the directions that the item pool actually
discriminates, and components with low variance across movies stay near the
prior. (The simulator is also a *scaled* version of the model's likelihood —
the τ=0.1 sharpening slows norm growth under the KL term — but cosine is
scale-invariant, so the plateau reflects genuinely unresolved directions, not
the scale mismatch.)

### Uncertainty calibration

![calibration](figs/fig_calibration.png)

After a turn-1 transient (the first observation inflates utility-scale
variance before evidence accumulates), the mean posterior std of item
utilities **shrinks monotonically and tracks realized top-1 regret** for both
policies — the model knows roughly how unsure it is.

---

## 3. Ablations (60 users × 2 seeds each)

### Final-turn NDCG@10 overview

| condition | active | random |
|---|---|---|
| headline (mixed channels, τ=0.1, prior 1.0) | 0.914 ± 0.006 | 0.884 ± 0.007 |
| pairwise only | 0.865 ± 0.015 | 0.854 ± 0.015 |
| choice(4) only | 0.914 ± 0.011 | 0.894 ± 0.013 |
| noise τ=0.05 | 0.916 ± 0.011 | 0.886 ± 0.012 |
| noise τ=0.3 | 0.863 ± 0.016 | 0.843 ± 0.018 |
| noise τ=1.0 | 0.749 ± 0.026 | 0.720 ± 0.026 |
| prior_var=0.5 | 0.909 ± 0.010 | — |
| prior_var=2.0 | 0.907 ± 0.012 | — |
| misspecified utility | 0.856 ± 0.016 | 0.822 ± 0.020 |

### Feedback channel

![channels](figs/fig_channels.png)

Choice-of-4 is the workhorse: **choice-only matches the mixed condition**
(0.914) while **pairwise-only lags** (0.865). A 4-way choice carries up to
log 4 = 2 bits per turn vs 1 bit for a pair, and the EIG scorer exploits
exactly that — under the mixed condition the active policy's behavior is
indistinguishable from choice-only. Pairs are only competitive under the
random policy early on.

### User noise (τ sweep)

![noise](figs/fig_noise.png)

Degradation is **graceful, not catastrophic**: near-deterministic users
(τ=0.05) match the headline, τ=0.3 costs ~0.05 NDCG@10, and even τ=1.0 —
heavily randomized choices — still reaches 0.749 (vs 0.58 prior floor). The
active-over-random gap **persists at every noise level** (~+0.02–0.03).

### Prior variance

![prior](figs/fig_prior_var.png)

Flat: 0.909 / 0.914 / 0.907 across prior_var ∈ {0.5, 1.0, 2.0}. The
sequential ELBO updates wash out the prior scale within a few turns; no tuning
sensitivity here.

### Misspecification stress test

![misspec](figs/fig_misspec.png)

With the simulator's true utility distorted by a non-linear term
(`u += 0.5·max_j φ_j`) the model's linear likelihood can no longer be exactly
right. Result: a uniform ≈0.06 NDCG@10 drop (0.856 vs 0.914 active) with the
same learning-curve shape, no collapse, and the **active advantage intact**
(0.856 vs 0.822). The linear posterior recovers the best linear approximation
of the distorted utility.

---

## 4. Hypothesis verdicts (from EXPERIMENT.md §8)

| | hypothesis | verdict |
|---|---|---|
| **H1** (recovery) | NDCG@10 ≥ 0.9 and cos ≥ 0.8 within 12 turns | **Partial.** NDCG@10 ✓ (0.914; crosses 0.9 at turn ~9 in the mean, median run at turn 5). Cosine ✗ (plateaus at 0.52). The engine recovers the *ranking-relevant* preference subspace, not the full 8-dim vector — see §2 discussion. |
| **H2** (active wins) | ≥30% fewer turns to target; dominates at every turn | **Supported.** Dominates at every turn with non-overlapping CIs from turn 1; median turns-to-target −44% (5 vs 9), mean −27% (6.19 vs 8.49) — the mean is dragged by censoring at 13, so the 30% bar is met in median but narrowly missed in mean. |
| **H3** (Bayesian value) | beat mean-of-liked, match-or-beat logistic, calibrated uncertainty | **Supported, with a caveat.** Active beats both baselines on everything. But on identical data the posterior *mean* slightly trails logistic MAP as a point ranker — the variational posterior's value is realized through EIG querying and calibrated uncertainty (which tracks regret), not point-estimation accuracy. |
| **H4** (robustness) | graceful degradation under noise & misspecification | **Supported.** Monotone, modest degradation across the τ sweep; −0.06 NDCG under a non-linear utility distortion; active edge survives all conditions; insensitive to prior variance. |

## 5. Takeaways & suggested next steps

1. **The setup transfers.** Validation results from the synthetic self-play
   setting carry over to an external benchmark with real held-out structure:
   active elicitation is genuinely more sample-efficient, not an artifact of
   the simulator sharing the model's embedding space.
2. **Prefer choice-sets over pairs** in the interface: equal cost per turn,
   ~2× the information, and the EIG scorer already knows it.
3. **The posterior mean is a mediocre point estimator.** If ranking accuracy
   per se matters, consider hybridizing: EIG for query selection + a MAP/refit
   step for the final ranking (cheap, and the logistic numbers suggest
   +0.01–0.015 NDCG@10 for free).
4. **Cosine plateau is worth a follow-up**: rank the *attributes* by posterior
   variance to confirm the unrecovered directions are the ones the movie pool
   doesn't discriminate (the 8-dim space makes this directly inspectable).
5. The turn-1 variance transient suggests the utility-scale mismatch
   (simulator τ=0.1 vs model τ=1) could be absorbed by a learnable temperature
   or likelihood weight — likely to speed early-turn convergence further.

## 6. Reproducing

```bash
source .venv/bin/activate
python test/run_experiment.py            # ~17 min CPU; writes test/results.json
python test/make_figures.py              # writes test/figs/*.png + prints tables
python test/run_experiment.py --quick    # 30-second smoke test
```

Determinism: users are drawn with a fixed sample seed; each dialogue is seeded
by `10_000·user + seed`, and active/random share seeds for paired comparison.
