# Evaluation plan: our model vs. literature baselines on mt_puzzles

Companion to [`BASELINES.md`](BASELINES.md). Goal: a fair, statistically honest
head-to-head on `mt_puzzles / movie_recommendation` that demonstrates **where and
why our latent-preference engine wins** — and reports honestly where it doesn't.

Our model's real edge (from [`test/results.md`](../test/results.md) and
[`neural/RESULTS.md`](../neural/RESULTS.md)) is **not** raw point-estimate
accuracy (logistic MAP slightly out-ranks our posterior mean). It is:

1. **Sample efficiency** — principled EIG query selection reaches the target in
   ~half the turns of random/heuristic querying.
2. **Cost & latency** — inference is milliseconds and free per turn; the
   amortized model is one forward pass. Frontier-LLM agents cost a paid API call
   *per turn*.
3. **Calibrated uncertainty** — the posterior's variance both drives query
   selection and tracks realized regret.
4. **Robustness** — graceful degradation under noisy and misspecified users.

The plan is built to make those four axes the measured story, on the benchmark's
**own metric** so the comparison is unimpeachable.

---

## 0. Success criteria (what "works better" means, concretely)

We declare success if, on the same 1000-user benchmark:

- **C1 (parity-at-lower-cost).** Our model matches or beats the published
  frontier-LLM **normalized-rank-of-final-pick** within CI, at **≥100× lower
  cost/latency per turn** and with **zero API dependency**.
- **C2 (sample efficiency).** Our active-EIG policy reaches NDCG@10 ≥ 0.9 (and
  the paper's rank target) in **significantly fewer turns** than random, LinUCB,
  LinTS, and the LLM agents (paired, non-overlapping CIs).
- **C3 (speed).** The amortized model matches the iterative model's quality while
  being ~9× faster per observation (already shown intra-system; here we add the
  cross-model latency table).
- **C4 (robustness).** Our active edge and ranking quality persist under the τ
  noise sweep and the misspecification stress test, with no collapse.

Non-goal: claiming our posterior *mean* is a better point ranker than logistic
MAP or a frontier LLM ranker — we expect a near-tie there and say so.

---

## 1. One shared harness for every model

Reuse [`test/run_experiment.py`](../test/run_experiment.py) verbatim for data,
the simulated user, and metrics. Every competitor implements a tiny adapter so
the dialogue loop, seeding, and scoring are *identical* across models:

```python
class Competitor(Protocol):
    def reset(self, ep): ...                       # new episode (seen/unseen pools)
    def select_query(self, ep, rng) -> Query:      # ("pair",(i,j)) | ("choice",idxs)
    def observe(self, query, response): ...         # ingest the user's answer
    def rank_unseen(self, ep) -> np.ndarray:        # scores over the 40 unseen movies
```

- **Our models** wrap `LatentPreferenceModel` (iterative) and
  `AmortizedPreferenceModel` (amortized) — already expose exactly this surface.
- **Bandits / classical Bayesian** are ~30-line pure-tensor adapters.
- **LLM agents** wrap an API client: `select_query` prompts for the next
  comparison, `observe` appends the Yes/No/No-Pref answer to the running
  transcript, `rank_unseen` asks for a final ordering (or score per item). The
  same `SimUser` answers, so the LLM faces the identical simulated user.

This guarantees the only thing that varies between rows of the results table is
the model — not the data, the user, or the metric.

---

## 2. Protocol harmonization (match the paper exactly)

To make the frontier-LLM comparison literal, adopt the mt_puzzles protocol as the
primary condition, and keep our richer channels as labeled extensions:

| knob | paper / primary condition | our extension |
|---|---|---|
| turns | 11 (10 interaction + 1 final pick) | 12, plus turns-to-target curve |
| query channel | binary pairwise, answer ∈ {Yes, No, **No Preference**} | + choice-of-4 (listwise) |
| user noise | deterministic-ish | τ ∈ {0.05, 0.1, 0.3, 1.0} sweep |
| primary metric | **normalized rank of final selected movie** | + NDCG@10/5, regret, top-1, Spearman, Kendall |
| split | 20 seen query / 40 unseen eval | unchanged |

**Action item:** add a **"No Preference" (tie)** response to `SimUser`
(e.g. `|u_i − u_j| < ε → tie`) and a tie-aware term in the pairwise likelihood,
so our model and the LLMs face the same three-way answer the paper uses. This is
a small, well-defined addition to `likelihoods.py`.

---

## 3. Metrics and what each one demonstrates

| metric | already computed? | what it shows | who it favors |
|---|---|---|---|
| normalized rank of final pick | yes (`rank_true_best`, `regret`) | **the paper's metric** — direct LLM comparison | sample-efficient elicitors |
| NDCG@10 / NDCG@5 | yes | full-ranking quality on unseen pool | good rankers |
| turns-to-target (NDCG@10 ≥ 0.9) | yes (derivable) | **sample efficiency** — our core claim | active EIG |
| top-1 accuracy | yes | hardest-case recommendation | — |
| Spearman / Kendall | yes | rank correlation with truth | — |
| cos(μ, θ*) | yes (our models only) | latent-direction recovery | interpretable models |
| **cost / turn (USD)** | new | API \$ per turn; 0 for ours | us |
| **latency / turn (ms)** | new (`observe ms/turn` exists) | wall-clock per decision | us, esp. amortized |
| calibration (pred-std vs regret) | yes | uncertainty quality | Bayesian models |

The cost and latency columns are new accounting we must add; everything else our
harness already produces.

---

## 4. Experiment grid

Run every applicable model through the shared harness on the **same users and
seeds** (paired design — each dialogue seeded by `10_000·user + seed`, active and
random share seeds, exactly as `test/` does today).

| # | experiment | models | scale | shows |
|---|---|---|---|---|
| E1 | **Headline head-to-head** | ours (iterative + amortized, active) vs frontier LLM agents vs PEBOL vs logistic MAP | 150 users × 3 seeds (LLMs: ≥120 users, budget-permitting) | C1: parity on paper metric at lower cost |
| E2 | **Sample-efficiency curve** | ours-active vs random / NeuralUCB / APO / qEUBO vs LLM agents | full | C2: turns-to-target, per-turn NDCG with CIs |
| E3 | **Query-policy ablation** | one fixed posterior, swap acquisition: random / NeuralUCB / Thompson / APO-active / **EIG** / **qEUBO** | 60 users × 2 | EIG ≈ qEUBO ≫ random; names what drives efficiency |
| E4 | **Speed/cost Pareto + amortized head-to-head** | all models; **amortized ours vs PABBO** (both single-forward-pass) | reuse E1 runs | C3: quality vs \$/latency scatter; amortized-vs-amortized parity |
| E5 | **Robustness** | ours-active vs best non-LLM baseline vs an LLM agent | τ sweep + misspecified utility | C4: graceful degradation, edge persists |
| E6 | **Inference-quality isolation** | ours posterior mean vs logistic MAP vs GP vs exact Bayesian, *all on random's feedback* | 150 × 3 | honest: where point estimates tie |

LLM-agent runs are the budget bottleneck; cap users to fit the API budget and
**`log()` the cap explicitly** in results so coverage is never overstated.

---

## 5. Statistical rigor

- **Paired comparisons** on identical (user, seed): report mean Δ and its 95% CI,
  plus the fraction of dialogues where ours ≥ competitor.
- **95% CIs** by bootstrap over dialogues for every cell; treat non-overlap as
  the bar for "dominates."
- **Multiple seeds** (≥3 headline) to average over user-simulator randomness.
- **Pre-registered hypotheses** (§6) decided *before* running, with a verdict
  table mirroring [`test/results.md`](../test/results.md) §4.
- **Determinism:** fixed sample seed for user selection; LLM calls at
  temperature 0 where supported, and the raw transcripts logged for audit.

---

## 6. Pre-registered hypotheses

| | hypothesis | how it's tested | what would falsify it |
|---|---|---|---|
| **H1** | Our active model matches/beats frontier-LLM agents on normalized-rank-of-final-pick within CI | E1 on the paper's protocol+metric | LLM agents beat us beyond CI |
| **H2** | Active EIG reaches the target in ≥30% fewer turns than random, LinUCB, LinTS, and LLM agents | E2/E3 turns-to-target, paired | gap not significant |
| **H3** | EIG ≈ qEUBO in quality at lower compute; both ≫ random | E3 | EIG materially worse than qEUBO |
| **H4** | Amortized model holds E1 quality at ~9× lower latency than iterative, matches PABBO (amortized peer), and ≫ lower \$ than LLMs | E4 latency/cost + amortized head-to-head | amortized quality drops out of CI |
| **H5** | Our advantage survives noise & misspecification | E5 | edge vanishes or model collapses |
| **H6** *(honesty)* | On identical data, our posterior mean ties (not beats) logistic MAP / LLM ranker as a *point* ranker | E6 | (reported either way) |

---

## 7. Cost & latency accounting (a first-class result, not a footnote)

For each model log: **\$/turn**, **\$/dialogue**, **ms/turn (CPU)**, **total
wall-clock**, and **external dependency** (none / local model / paid API). The
intended punchline: our model delivers comparable elicitation quality at
**~0 marginal cost and millisecond latency**, where an LLM agent spends a paid
call and hundreds of ms–seconds per turn. This Pareto plot (quality vs. cost) is
often more persuasive than the quality number alone.

---

## 8. Risks & mitigations

| risk | mitigation |
|---|---|
| **LLM API cost/availability** | cap users, cache transcripts, allow citing the paper's published numbers for the headline metric; re-run only enough for the extra metrics |
| **Unfair LLM prompting** (we could hobble the LLM) | use the paper's prompt format; publish prompts; have the LLM-agent reproduce the paper's reported number as a sanity check before trusting our run |
| **PEBOL needs text** | template attributes → sentences (documented), or scope PEBOL to the synthetic text channel; mark as adaptation, keep it optional |
| **"We tuned ours, not theirs"** | all non-LLM baselines share our posterior/feedback stream; tune nothing per-model beyond each method's standard hyperparameters; report them |
| **Simulator favors our likelihood** | already mitigated in `test/` via the misspecification ablation; keep it, and add the GP baseline that does *not* assume linearity |
| **Cherry-picking metric** | pre-register §6; report the full metric grid for every model, including the one where we tie (H6) |

---

## 9. File layout & milestones

```
evaluation/
  README.md            orientation
  BASELINES.md         the model catalog (this PR)
  PLAN.md              this plan
  competitors/         M1  adapters implementing the Competitor protocol
    bayesian_linear.py     exact/Laplace Gaussian posterior + EIG (ours, reference)
    apo.py                 Active Preference Optimization (active-RLHF, BTL)
    neural_dueling.py      Neural Dueling Bandits (UCB/TS, nonlinear)   (stretch)
    qeubo.py               qEUBO acquisition over a GP-preference surrogate
    pabbo.py               PABBO amortized PBO — head-to-head for neural/ (stretch)
    llm_agent.py           frontier-LLM in-context agent (API client)
    pebol.py               PEBOL port + NL templating                   (stretch)
  harness.py           M1  shared loop over Competitor (wraps test/run_experiment)
  run_eval.py          M2  experiment grid E1–E6, writes evaluation/results.json
  make_figures.py      M2  Pareto + curves + verdict tables
  RESULTS.md           M3  writeup in the style of test/results.md
```

- **M0 — protocol parity.** Add "No Preference"/tie to `SimUser` +
  `likelihoods.py`; confirm our model + harness still pass `--quick`.
- **M1 — cheap baselines.** Implement Family C + D adapters (pure tensor) and the
  shared `harness.py`; reproduce `test/` numbers for our model through the new
  loop (regression check). *No API needed — this alone yields E2/E3/E6.*
- **M2 — LLM agents.** Add `llm_agent.py`; reproduce the paper's frontier number
  as a sanity check; run E1/E4/E5 within budget.
- **M3 — write up.** `RESULTS.md`: the metric grid, Pareto plot, sample-efficiency
  curves, verdict table against §6. Stretch: PEBOL (Family B).

**Recommended first step:** M0 + M1 — they need no API, plug straight into the
existing harness, and already deliver the sample-efficiency and inference-quality
stories (C2, H2, H3, H6). The LLM head-to-head (C1/H1) follows once API budget is
allocated.

---

## 10. References

See [`BASELINES.md`](BASELINES.md) §References for the full citation list (the
benchmark, PEBOL, zero-shot LLM rankers, Viappiani–Boutilier EVOI, LinUCB, LinTS,
BALD, GP preference learning, and the choice-model foundations).
