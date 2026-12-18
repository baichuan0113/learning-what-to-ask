# Results: our latent-preference engine vs. literature baselines on mt_puzzles

Head-to-head on `arianhosseini/mt_puzzles` (`movie_recommendation`): **100
held-out users**, hidden linear utility over 8 attributes, 20 seen / 40 unseen
movies, 12 dialogue turns, user-noise τ = 0.1. Every model is driven through the
**same** dialogue loop, user simulator, and ranking metrics
([`harness.py`](harness.py)) — only the model differs. Selected per the user's
choice from [`BASELINES.md`](BASELINES.md) / [`PLAN.md`](PLAN.md):

| competitor | family | what it is |
|---|---|---|
| **Ours (active EIG)** | — | **amortized neural posterior** over θ — the trained §9 dialogue encoder reads off `(μ_t, Σ_t)` in one forward pass per turn (`neural/`) — driven by active expected-information-gain query selection (`latent_pref/active.py`) |
| **PABBO (official, ICLR'25)** | C (amortized PBO) | the **authors' published code** ([xinyuzc/PABBO](https://github.com/xinyuzc/PABBO)) — TNP surrogate + learned acquisition; **GPU-trained** on their synthetic GP sampler and evaluated separately (see [`PABBO_OFFICIAL_HOWTO.md`](PABBO_OFFICIAL_HOWTO.md) / [`pabbo_hpc/`](pabbo_hpc)) |
| **Logistic MAP** | E (floor) | L2-regularized point estimate of θ on a random feedback stream |
| **Mean-of-liked** | E (floor) | average φ of chosen items; ignores rejected |

---

## TL;DR

- **Our model wins on ranking quality and crushes everyone on sample
  efficiency.** Final NDCG@10 **0.927 ± 0.012**, and it reaches the 0.9 target in
  a **median of 4 turns** (mean 4.6, only **3%** of users never reach it) — vs 7
  for the next-best (Logistic MAP) and 13 for mean-of-liked. From turn 1 it
  already leads every baseline (0.796 vs ≤ 0.716).
- **The amortized encoder also gives the best point estimate.** With the trained
  §6/§9 encoder, the posterior mean now recovers the utility direction far better
  than any baseline — **cos(μ,θ\*) = 0.940** vs 0.627 (Logistic) / 0.274
  (mean-of-liked). This is a change from the iterative variational model, whose
  *mean* was a mediocre point estimator (cos ≈ 0.53) and won purely through the
  active policy. Amortization buys **both** a strong point estimate *and* the
  active-query sample efficiency.
- **Inference is a single forward pass.** The amortized model spends **~17 ms per
  turn** (EIG selection + one encoder forward), down from ~29 ms for the iterative
  ELBO model — the §6 amortization payoff, at *higher* quality.
- **GPU-trained PABBO is the fastest but ranks last here.** Trained on an HPC GPU
  via [`pabbo_hpc/`](pabbo_hpc), the official PABBO reaches **0.755 ± 0.020**
  NDCG@10 — a large jump over the CPU-budget run (0.614), confirming training
  budget mattered — yet it still lands **below every in-harness baseline**,
  including mean-of-liked (0.789). Its genuine win is **speed**: **~2 ms/turn**,
  the cheapest of all (one forward pass, the amortized-PBO payoff). The most
  likely reason it trails on quality is a **train/test mismatch** — PABBO is
  trained on a nonlinear synthetic GP sampler, while mt_puzzles utilities are
  linear — not a budget artifact this time. (The old CPU run is kept aside as
  `pabbo_official.json.cpu_bak`.)

---

## Headline results (final turn, 100 users, 95% CI)

| method | channel · policy | NDCG@10 ↑ | regret ↓ | cos(μ,θ\*) | turns→0.9 (med / mean / never) | decision ms/turn |
|---|---|---|---|---|---|---|
| **Ours (active EIG)** | pair+choice · **active** | **0.927 ± 0.012** | **0.080** | **0.940** | **4 / 4.6 / 3%** | 17.1 |
| Logistic MAP | random · point est. | 0.890 ± 0.014 | 0.120 | 0.627 | 7 / 8.0 / 31% | 0.05\* |
| Mean-of-liked | random · point est. | 0.789 ± 0.023 | 0.250 | 0.274 | 13 / 10.7 / 67% | 0.02 |
| PABBO (official, ICLR'25)† | pair · learned AF | 0.755 ± 0.020 | 0.299 | 0.507† | 13 / 11.8 / 86% | **1.99** |

`turns→0.9` counts the first turn NDCG@10 ≥ 0.9 (13 = never within 12 turns);
"never" = fraction of users not reaching 0.9. `decision ms/turn` times
select-query + belief-update (ranking is eval-only, excluded). \*Logistic MAP's
online cost is ~0 because it defers a one-time 150-step refit to ranking time.
†Official PABBO is GPU-trained via [`pabbo_hpc/`](pabbo_hpc) and evaluated by the
same protocol (`make_figures.py` auto-merges its `pabbo_official.json`). It has no
explicit θ, so its **cos is a derived quantity** — the linear direction that best
explains its predicted utilities (least-squares), cosined against the truth; see
`cos_direction()` in `pabbo_hpc/pabbo_official_eval.py`. Bold **1.99 ms/turn** is
the fastest decision cost in the table (single forward pass).

---

## Figures

### Convergence — NDCG@10 vs. turn
![convergence](figs/convergence.png)

Our model (red) separates from every baseline at **turn 1** (0.796 vs ≤ 0.716)
and stays on top throughout. Logistic MAP (orange) is the strongest baseline but
trails by ~0.03–0.05 NDCG@10 for most of the dialogue; mean-of-liked (gray)
saturates below 0.80. GPU-trained PABBO (purple) climbs from 0.600 to 0.755 but
stays at the bottom of the pack — its nonlinear GP-trained surrogate transfers
only partially to this linear-utility benchmark.

### Final NDCG@10 and regret
![final metrics](figs/final_metrics.png)

### Sample efficiency — median turns to NDCG@10 ≥ 0.9
![turns to target](figs/turns_to_target.png)

The clearest separation: our active policy needs a **median of 4 turns** (and
reaches 0.9 for 97% of users); Logistic MAP needs 7; mean-of-liked and PABBO
don't reach 0.9 for the median user within 12 turns (86% of PABBO's users never
do). The posterior's calibrated uncertainty drives EIG query selection, so each
turn carries more information.

### Quality vs. per-turn cost (Pareto)
![speed vs quality](figs/speed_quality.png)

Our model buys the best quality at ~17 ms/turn — EIG over 190 pairs + 120
choice-sets plus **one** encoder forward pass (the amortized inference of §6,
replacing the iterative model's ~29 ms per-turn ELBO). PABBO sits at the
bottom-left — cheapest per turn (1.99 ms, a single forward pass) but lowest
quality here, the opposite corner from our quality-first point. The
point-estimate baselines are also near-free per turn but rank between the two.

### Direction recovery — cos(μ, θ\*) per baseline
![cosine](figs/cosine.png)

This experiment measures how well each method's **inferred** preference vector
`μ` (its `theta_hat()`) aligns with the user's **true** hidden utility `θ*`,
turn by turn — `cos(μ, θ*) = ⟨μ, θ*⟩ / (‖μ‖‖θ*‖)`, averaged over 100 users (the
metric `harness.eval_ranking` already records each turn). It isolates *belief
accuracy* from ranking: a method can rank well without recovering the direction,
and vice-versa.

| method | cos turn 0 (prior) | turn 1 | turn 6 | **final (turn 12)** |
|---|---|---|---|---|
| **Ours (active EIG)** | 0.858 | 0.880 | 0.931 | **0.940 ± 0.005** |
| Logistic MAP | 0.000 | 0.234 | 0.468 | 0.627 ± 0.029 |
| PABBO (official)† | 0.581 | 0.536 | 0.506 | 0.507 ± 0.045 |
| Mean-of-liked | 0.000 | 0.141 | 0.214 | 0.274 ± 0.032 |

Two things stand out. **(1)** The amortized encoder converges to a near-perfect
direction (0.940) and dominates at *every* turn — the gap over Logistic MAP
(0.627) is large and well outside the CIs. **(2)** The baselines start at cos = 0
(their `θ̂` is the zero vector before any feedback, so cosine is undefined → 0),
while our encoder's learned **prior mean** already sits at 0.858. That high start
is partly real signal and partly a benchmark artifact: mt_puzzles' ground-truth
weights are **all non-negative**, and the encoder's learned prior mean points in
a generic all-positive direction, which has high cosine with any non-negative
`θ*` even before observations. The honest read is the *improvement under
feedback* (0.858 → 0.940) plus the consistent, large margin over the baselines —
not the absolute turn-0 value.

**†PABBO uses a derived direction.** It has no explicit θ, so its cosine is the
linear direction that best explains its predicted utilities (least-squares fit),
cosined against the same `θ_eff` — "what linear preference does PABBO's ranking
imply?" Comparable in space to the baselines' `θ̂`, but a projection of a nonlinear
surrogate, not an exact weight (`cos_direction()` in
[`pabbo_hpc/pabbo_official_eval.py`](pabbo_hpc/pabbo_official_eval.py)). The telling
pattern: PABBO's implied direction starts at 0.581 and **drifts slightly *down* to
0.507** — it does *not* sharpen with feedback, and Logistic MAP overtakes it around
turn 8. Its surrogate isn't converging toward the linear truth, consistent with the
train/test mismatch that caps its ranking. So PABBO recovers a moderate, static
linear direction while our amortized posterior actively sharpens toward θ\*.

---

## Per-competitor analysis

**Ours (active EIG).** Best NDCG@10, dramatically best sample efficiency, **and**
best direction recovery. The turn-1 jump to 0.796 (vs ≤ 0.716 for all baselines)
is the EIG selector spending the first question where it most reduces posterior
entropy. Unlike the iterative variational model — whose posterior *mean* was a
weak point estimator (cos ≈ 0.53) so its win came only from active querying — the
**amortized encoder's mean is the strongest point estimator here** (cos 0.940),
because it was trained end-to-end to map a dialogue history to a calibrated
posterior. So the amortized model collects *both* prizes: a sharp point estimate
and the active-query sample efficiency, at single-forward-pass cost.

**Logistic MAP.** The strongest baseline (final NDCG@10 0.890, cos 0.627). But on
a random feedback stream it needs ~7 turns to hit 0.9 and has no uncertainty to
drive querying. It is now clearly behind our amortized posterior on both ranking
and direction — the gap the iterative model couldn't open on direction, the
amortized encoder does.

**Mean-of-liked.** Weakest direction recovery (cos 0.274) because it ignores the
*rejected* items entirely — the contrastive information in a choice carries most
of the signal, which this baseline throws away.

**PABBO (official, ICLR'25).** We run the **authors' published code**
([xinyuzc/PABBO](https://github.com/xinyuzc/PABBO)) — their TNP surrogate +
learned acquisition — **GPU-trained** on their synthetic GP sampler and evaluated
through an adapter that maps mt_puzzles onto their `forward(...)` interface
([`PABBO_OFFICIAL_HOWTO.md`](PABBO_OFFICIAL_HOWTO.md)). The GPU run reaches
**0.755 NDCG@10** (Spearman 0.394, cos 0.507) — a large lift over the
CPU-budget run (0.614), so the earlier near-floor number really was undertraining.
**But even properly trained, PABBO ranks last in this comparison** (below
mean-of-liked's 0.789), reaches 0.9 for only 14% of users, and its implied
direction is static (0.58 → 0.51). The likeliest cause is **distribution
mismatch, not budget**: PABBO is trained on a *nonlinear* GP-function sampler,
whereas mt_puzzles utilities are *linear*, so its surrogate's inductive bias is
miscalibrated to this benchmark. Where PABBO genuinely wins is **inference cost**:
**1.99 ms/turn**, the cheapest in the table — a single forward pass through the
amortized surrogate, ~9× cheaper than our EIG+encoder turn. That is the
amortized-PBO speed payoff the method was designed for; the quality gap here is a
benchmark-fit story, and a linear-utility-trained PABBO would be the fair
follow-up.

---

## How the experiment runs (code map)

All code is in `evaluation/`, documented at module level. One-time + run:

```bash
source .venv/bin/activate
# 1. Run the head-to-head on 100 mt_puzzles users (~1 min CPU)
PYTHONPATH="$PWD:$PWD/evaluation" python evaluation/run_eval.py --users 100   # -> evaluation/results.json
# 2. Render figures + headline table
PYTHONPATH="$PWD:$PWD/evaluation" python evaluation/make_figures.py           # -> evaluation/figs/*.png
# quick smoke test:
python evaluation/run_eval.py --quick            # 8 users
```

> The scripts import each other, `latent_pref/`, and `neural/` by bare name, so
> run them with the repo root and `evaluation/` on the path (`PYTHONPATH` above).
> The "Ours" competitor loads the trained dialogue encoder from
> `neural/ckpt/encoder.pt`.

The **official PABBO** row is produced separately (different Python env, AGPL code
kept outside this repo) — see [`PABBO_OFFICIAL_HOWTO.md`](PABBO_OFFICIAL_HOWTO.md);
`make_figures.py` auto-merges its `pabbo_official.json` if present.

| file | role |
|---|---|
| [`harness.py`](harness.py) | loads mt_puzzles episodes, the `UserSim` (pair/choice answers), ranking metrics, and the shared `run_dialogue` loop |
| [`competitors.py`](competitors.py) | the three in-harness models behind one `reset/select_query/observe/rank_unseen` interface |
| [`run_eval.py`](run_eval.py) | runs the grid, writes `results.json` (trajectories, final metrics + CIs, turns-to-target, latency) |
| [`make_figures.py`](make_figures.py) | renders the five figures (convergence, final metrics, turns-to-target, speed/quality, cosine) and the headline table (auto-merges `pabbo_official.json`) |
| [`pabbo_hpc/`](pabbo_hpc) | bundle to train the official PABBO on an HPC GPU + the eval adapter |

Determinism: users are sampled with a fixed seed; each dialogue is seeded by
`10_000·user + seed`. Re-running reproduces these numbers exactly.

---

## Honest caveats & adaptations

- **"Ours" is the amortized model, trained on the simulator — mt_puzzles is OOD.**
  The §9 encoder is trained on the synthetic preference simulator and **never**
  sees mt_puzzles, so these numbers are a genuine out-of-distribution test. The
  active-EIG selection is the same policy used by the iterative model; only the
  belief model is swapped (`AmortizedPreferenceModel` for `LatentPreferenceModel`).
- **PABBO is GPU-trained, but on a different distribution than the benchmark.**
  `PABBO (official, ICLR'25)` is run from [xinyuzc/PABBO](https://github.com/xinyuzc/PABBO)
  in an isolated env, GPU-trained on **their synthetic GP-function sampler** and
  evaluated via our adapter — see [`PABBO_OFFICIAL_HOWTO.md`](PABBO_OFFICIAL_HOWTO.md)
  and [`pabbo_hpc/`](pabbo_hpc). Its 0.755 is a real, properly-trained number (the
  CPU-budget 0.614 is kept as `pabbo_official.json.cpu_bak` for the record), but
  the comparison is **not** like-for-like on training distribution: PABBO learns a
  nonlinear GP prior while mt_puzzles utilities are linear, and its cosine is a
  *derived* linear proxy (`cos_direction()`), not a native θ. The fair next step
  is to retrain PABBO on a linear-utility sampler. The upstream AGPL-3.0 code is
  **not vendored** here (kept in a separate clone); only the resulting
  `pabbo_official.json`, the HOWTO, and the HPC bundle are committed.
- **Frontier-LLM agents (Family A) and the published-metric head-to-head are not
  in this run** — they need API budget (see PLAN §7). This run is the no-API tier
  (Families C/E), which already delivers the sample-efficiency and
  inference-quality stories.
- **User-noise settings.** Pair/choice answers use τ = 0.1 (sharp). All methods
  are answered at the same reliability, so none is advantaged by an unfairly clean
  or noisy user.
- **Single seed, 100 users.** CIs are over users; a multi-seed run would tighten
  them further. Scale up via `--users`/`--seeds`.

---

## Hypothesis verdicts (vs. [`PLAN.md`](PLAN.md) §6)

| | hypothesis | verdict |
|---|---|---|
| **H2** | active EIG ≥30% fewer turns than baselines | **Supported.** Median 4 turns vs 7 (Logistic) / 13 (mean-of-liked) — −43% vs the best baseline. |
| **H4** | amortized matches quality at far lower cost | **Split.** *Cost:* confirmed — both amortized models are cheap, PABBO cheapest at 1.99 ms/turn (single forward pass). *Quality:* our amortized encoder matches+exceeds the iterative model (0.927 vs 0.904); GPU-trained PABBO does **not** match quality here (0.755, last place), but that traces to a train/test distribution mismatch (nonlinear GP prior vs linear utilities), not the amortization itself. So amortization buys speed for free; matching *quality* needs a training distribution aligned with the target. |
| **H6** (honesty) | our posterior *mean* ties, not beats, a point ranker | **Updated — now beats.** This held for the *iterative* model (mean cos 0.53 ≈ Logistic). The **amortized** posterior mean clearly beats every point ranker on direction (cos 0.940 vs 0.627), so the win is no longer "active policy only" — amortization improves the point estimate too. |

Bottom line: against current, reputable baselines on the benchmark's own data —
including the **GPU-trained official PABBO** — our amortized latent-preference
engine delivers the **best ranking, by far the best sample efficiency, and the
best point estimate**. PABBO is the cheapest per turn (1.99 ms) but ranks last
here, a benchmark-fit story (nonlinear GP training vs linear utilities) we call
out honestly rather than read as a verdict on the method.
