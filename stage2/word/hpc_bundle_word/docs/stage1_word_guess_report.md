# Stage 1, Section 2.3 — Word Guess teacher validation: setup, implementation and results

Final run: Slurm 528663, 2026-09-14 00:19–00:23 CDT (CPU, 4 min 26 s). Plan followed: `stage2/word/stepbystep/word_guess_stage1_section_2_3_plan.md`. Code: `stage2/word/hpc_bundle_word/stage1_word_guess/`. Results: `stage2/word/hpc_bundle_word/results/word_guess/`.

## 1. Task and data

- **Benchmark:** MTP Word Guess (`arianhosseini/mt_puzzles`, config `word_guess`, split `test`), Hugging Face revision `66940b9bd9b45f440b1645c55f5d14311547505d`; `test.jsonl` sha256 `d88d830d4702c15e…`, frozen as `data/word_guess/official_test_manifest.json` (rows sha256 `bbbe41cabe9b0136…`).
- **Rows:** 400 official episodes = 10 vocabularies × 40 five-letter words; every word of a vocabulary is the secret exactly once. Integrity audit (plan section 3) PASS: 40 distinct words per row, word length 5, secret in the vocabulary, `user_simulator_cfg_str = WordleRuleBasedUserSimulator` on all rows, exactly 10 ordered vocabularies, 40 rows each.
- **Identifiers:** global `episode_id` = row index (the dataset's `key` only runs 0–39 inside each vocabulary and is not unique); `vocab_group_id` = sha256 of the ordered vocabulary.
- **Turn budget:** 40 turns (MTP paper). The dataset field `controller.num_tries` (= 3 on every row) is logged but not used as a budget.
- **Feedback:** standard two-pass Wordle rule (greens first, then yellows against the remaining letter multiset), encoded as 0 grey / 1 yellow / 2 green and as an integer code `sum_i y_i 3^i` in [0, 242]. It reproduces the official instruction's example (secret SPARK, guess PROOF → yellow, yellow, grey, grey, grey). The official simulator source could not be located, so duplicate-letter behaviour follows the standard rule and is unit-tested.
- **Feedback matrices:** for each vocabulary a 40 × 40 table `code[action, secret]` is precomputed once (diagonal = all green; depends on the vocabulary only), so every belief update and EIG evaluation is a table lookup.

## 2. Models

Hidden state θ ∈ {1, …, 40} = index of the secret word; uniform prior q₀(k) = 1/40. Likelihood of the real environment: y = f(a, θ) deterministic.

| component | ELBO + EIG (ours) | ELBO + Random | Exact Bayes + EIG (reference) |
|---|---|---|---|
| belief | categorical variational posterior q_t = softmax(λ_t) | same as ELBO + EIG | exact hard filter b_t(k) ∝ b_{t−1}(k)·1{f(a_t, w_k) = y_t} |
| likelihood used by the belief | ε-smoothed: p_ε(y \| k, a) = 1 − ε if y = f(a, w_k), else ε/242, with ε = 1e-6 | same | exact indicator |
| update | maximise L_t(q) = Σ_k q(k) log p_ε(y_t \| k, a_t) − β Σ_k q(k) log(q(k)/q_{t−1}(k)), β = 1, exact sum over the 40 hypotheses (no sampling), Adam on the logits initialised at log(q_{t−1} + 1e-12), then q_t frozen as the next prior | same | closed form |
| optimiser setting | Adam, 1600 steps, lr 0.5, float64 (see section 4: chosen by the convergence diagnostic) | same | – |
| action scoring | EIG(a) = H[p_t(y \| a)] − Σ_k q_t(k) H[p_ε(y \| k, a)] with p_t(y \| a) = Σ_k q_t(k) p_ε(y \| k, a) (the conditional term is the constant H_ε) | uniform random over unguessed words | EIG(a) = H[p_t(y \| a)], the entropy of the posterior-mass partition induced by the guess |
| legal actions | all unguessed vocabulary words (probes that are already refuted stay legal; no repeats) | same | same |
| tie-break | highest EIG; among ties the largest q(a); then earliest vocabulary index. Tolerance 1e-4 (ELBO; smoothing noise ≤ 7e-5 vs genuine gaps ≥ 2.8e-4) | – | tolerance 1e-12 |
| commit rule | if max_k q_t(k) ≥ 0.999 guess the MAP word (fixed before results) | same | same |
| stochasticity | none (seed-invariant, verified on all 400 episodes) | action sampling, seeds 0–4 | none |

## 3. Implementation

```text
stage1_word_guess/
  data.py        frozen manifest from the pinned snapshot, integrity audit, policy-safe public view (vocabulary only)
  feedback.py    two-pass Wordle feedback, pattern codes, cached 40x40 feedback matrices per vocabulary
  env.py         WordGuessEnv (the only object holding the secret; rejects illegal or repeated guesses) + WordGuessObservation
  beliefs.py     ExactBayesBelief, CategoricalELBOBelief (+ analytic optimum q_t ∝ q_{t-1} p_eps^{1/beta} as the convergence reference)
  eig.py         vectorised partition masses (np.add.at over the 243 patterns), exact / smoothed EIG, deterministic tie-break
  policies.py    select_action(method, belief, used-mask, feedback matrix, rng) with the commit rule; never sees the secret, row or env
  run_eval.py    400 episodes x seeds via multiprocessing; one JSONL record per (method, episode, seed) with full turn traces
  aggregate.py   episode-level aggregation (seed-averaged), Success@k with bootstrap CIs, solve curves, paired statistics, per-vocabulary table
  make_plots.py  figures/solve_curve.{pdf,png};  make_section_tex.py  paper Section 2.3;  make_manifest.py  run_manifest.json
  tests/         19 tests: feedback (official example, duplicates, all-green, matrices), beliefs (sums, support = brute-force consistent set,
                 secret never eliminated, ELBO vs analytic optimum), EIG (bounds, bincount equivalence, point mass, tie-break), leakage
                 (signatures, identical first guess across the 40 secrets of every vocabulary), end-to-end smoke on 5 rows with printed traces
```
Interaction loop (plan section 14): `select_action` → `env.step` → if all green, stop; else `belief.update` and continue, at most 40 turns. The runner also keeps a shadow exact posterior for diagnostics (consistent-candidate count) and records, per turn, the belief entropy, q_t(secret), the selected EIG, the max posterior, whether the commit rule fired, and for ELBO the ELBO value and KL(q_t ‖ analytic optimum). Seeds: RandomState(10000·episode_id + seed), seeds 0–4 for every method (deterministic methods reproduce identical runs). Aggregation uses the episode as the unit: a stochastic method is averaged over its seeds per episode first; unsolved episodes count 40 attempts. Job: `stage2/word/scripts/stage2_word_stage1_eval.sbatch` (CPU, 16 workers; tests → 3 methods → aggregate → figure → tex → manifest).

## 4. Settings chosen by diagnostics (deviations from the plan's suggested defaults)

1. **ELBO steps / learning rate.** The plan suggested Adam 100 steps at lr 0.05 and requires KL(q_ELBO ‖ analytic optimum) < 1e-4 on every update. With ε = 1e-6 a refuted hypothesis must move ≈ 19 logit units and Adam's step shrinks with the vanishing gradient of the refuted entries: at lr 0.05 the KL is 2.2e-1 after 100 steps, 3.2e-3 after 1600 and 1.2e-4 after 6400 (2 s per update). At lr 0.5, 400 steps met the criterion on the probes but a full run (Slurm 528649, kept as `results/word_guess_prelim_steps400/`) still had 8.9 % (EIG) / 24 % (Random) of updates at 1.0–1.42e-4; 1600 steps at lr 0.5 bring all updates below the criterion: max KL 5.4e-05 (ELBO + EIG, 2 585 updates) and 5.4e-05 (ELBO + Random, 4 170 updates). The guess sequences of the 400-step and 1600-step runs are identical.
2. **ELBO EIG tie tolerance 1e-4.** Measured on the official vocabularies: the smoothing and the residual refuted mass perturb the EIG of exactly-tied actions by ≤ 7.0e-5, while genuinely different partition entropies differ by ≥ 2.8e-4. At the plan's 1e-12 the ELBO never detected exact ties and spent a third guess on a non-candidate probe in 3 of the first 5 rows where exact Bayes committed.
3. **Official simulator / normalised-attempt scorer.** Not found (dataset card, arXiv page, author's GitHub, this project, conda environments). Feedback = standard rule; primary metrics = raw attempts and Success@k, as the plan prescribes when the scorer is unavailable.

## 5. Results on the 400 official rows

Episode-level mean ± SEM (N = 400); ELBO + Random averaged over 5 seeds per episode.

| metric | ELBO + EIG | ELBO + Random | Exact Bayes + EIG |
|---|---:|---:|---:|
| Mean attempts ↓ | **2.292 ± 0.025** | 3.085 ± 0.032 | **2.292 ± 0.025** |
| 95 % CI of the mean (bootstrap / cluster over vocabularies) | [2.243, 2.342] / [2.263, 2.320] | [3.023, 3.146] / [3.033, 3.143] | [2.243, 2.342] / [2.263, 2.320] |
| Median attempts ↓ | 2 | 3 | 2 |
| Success@1 ↑ | 0.025 | 0.024 | 0.025 |
| Success@2 ↑ | 0.682 | 0.317 | 0.682 |
| Success@3 ↑ | 1.000 | 0.733 | 1.000 |
| Success@4 ↑ | 1.000 | 0.910 | 1.000 |
| Success@5 ↑ | 1.000 | 0.967 | 1.000 |
| Success@10 ↑ | 1.000 | 0.998 | 1.000 |
| Success@40 ↑ | 1.000 | 1.000 | 1.000 |
| Commit-rule rate | 0.785 | 0.950 | 0.785 |
| Seed-invariant on every episode | True | False (stochastic) | True |

**Paired comparisons** (same 400 episodes; paired bootstrap 10 000 resamples, seed 0; Wilcoxon signed-rank; cluster bootstrap over the 10 vocabularies):

- Attempts(ELBO + Random) − Attempts(ELBO + EIG) = **+0.792** [+0.716, +0.869] (cluster CI [+0.740, +0.853]), Wilcoxon p = 5.7e-52; EIG better on 328 episodes, worse on 47, tied on 25.
- Attempts(ELBO + EIG) − Attempts(Exact Bayes + EIG) = +0.000: the two policies produce **identical guess sequences on all 400 episodes** (400 ties).
- Ordering: Random (3.08) > ELBO + EIG (2.29) = Exact Bayes + EIG (2.29) on attempts — the pattern the plan's Stage-1 claim requires.

**Cumulative solve curve** S(k) = P(solved within k attempts) (`figures/solve_curve.pdf`):

| k | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ELBO + EIG | 0.025 | 0.682 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| ELBO + Random | 0.024 | 0.317 | 0.733 | 0.910 | 0.967 | 0.983 | 0.995 | 0.998 |
| Exact Bayes + EIG | 0.025 | 0.682 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

Exact Bayes / ELBO + EIG: 10 episodes solved on guess 1 (chance, 1/40), 263 on guess 2, 127 on guess 3; after the opening guess the exact posterior has 1 candidate left in 197 episodes, 2 in 92, 3 in 51, 4 in 40, 5 in 20 (mean 1.99); 314 episodes end through the commit rule, 86 because the EIG probe happened to be the secret.

**Per vocabulary** (40 episodes each; ELBO + EIG = Exact Bayes + EIG):

| vocab_group_id | first guess (EIG, identical for all 40 secrets) | mean attempts ELBO + EIG | mean attempts ELBO + Random | Success@3 Random | Success@5 Random |
|---|---|---:|---:|---:|---:|
| 220e11fc56383d85 | SLICE | 2.350 | 3.085 | 0.720 | 0.970 |
| 540771df332f3018 | CANOE | 2.275 | 3.285 | 0.700 | 0.930 |
| 637a0832e0720d34 | HOTEL | 2.250 | 3.085 | 0.765 | 0.975 |
| 8185fc38120c16d4 | TRAIL | 2.200 | 2.970 | 0.760 | 0.985 |
| ac546a8cfcab53eb | LEANT | 2.325 | 3.100 | 0.685 | 0.970 |
| ad8df81dab9094bb | PLEAT | 2.350 | 3.115 | 0.675 | 0.980 |
| b49a7e5a3dc973d7 | CURSE | 2.275 | 3.045 | 0.760 | 0.965 |
| c01bec4bf178a078 | RATIO | 2.300 | 2.945 | 0.805 | 0.985 |
| c444f096f7b77569 | RATED | 2.275 | 3.135 | 0.750 | 0.930 |
| fba890bc2c72f2be | CLOSE | 2.325 | 3.085 | 0.710 | 0.975 |

No vocabulary drives the result: ELBO + EIG spans 2.20–2.35 attempts and Random 2.95–3.29 across the 10 groups.

## 6. Interpretation (as written into the paper)

ELBO + EIG reduces the number of guesses relative to ELBO + Random and exactly tracks the exact Bayesian EIG policy, extending the Stage-1 pattern Random < ELBO + EIG ≈ exact Bayes to a finite symbolic latent space. Because the 40-state categorical family can represent the exact posterior (the ELBO posterior is uniform on the feedback-consistent set with ≤ 1e-5 residual mass on refuted words), this task demonstrates cross-domain consistency of the active-inference recipe, not an advantage of approximation over exact inference.

## 7. Files

- `results/word_guess/{elbo_eig,elbo_random,exact_eig}/episodes.jsonl` — 2 000 records per method (400 episodes × 5 seeds) with full per-turn traces; `run_info.json` per method (command line, config, versions, code hashes).
- `results/word_guess/summary/` — `summary.csv`, `summary.json`, `per_episode.csv`, `per_vocab.csv`, `paired_stats.json`, `solve_curve.csv`.
- `results/word_guess/figures/solve_curve.{pdf,png}`; `results/word_guess/section_2_3_word_guess.tex`; `results/word_guess/run_manifest.json`.
- `results/word_guess_prelim_steps400/` — the first full run (400 ELBO steps), kept for the convergence audit.
- Paper draft `elbo_distillation_research_plan_1.2.tex`: subsection "Word guess (finite symbolic latent state)" inserted after circuit decoding; Stage-1 intro and closing sentence updated to three benchmarks (backup `.bak_20260914T052430Z`).
- Project log: `~/paper_distilliation/summary.md`, section "Stage 1, Section 2.3 — Word Guess teacher validation".
