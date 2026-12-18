# Experiment: Benchmarking Latent Preference Inference on `mt_puzzles/movie_recommendation`

## 1. Motivation

The current system (`latent_pref/`) learns a **stationary latent preference vector
θ** from sequential multi-turn feedback and uses the posterior to rank items. Today
it is only validated on a *self-generated* setup: the "ground-truth" preference is an
LM embedding of a hand-written persona string, items are hand-written movie blurbs,
and the user simulator samples feedback from the same likelihood the model assumes.
That tests internal consistency but not whether the machinery recovers a *real,
externally-defined* preference.

The HuggingFace dataset
[`arianhosseini/mt_puzzles`](https://huggingface.co/datasets/arianhosseini/mt_puzzles)
(config `movie_recommendation`) gives us exactly that missing ground truth: **1000
independent users**, each with a known linear utility function over **8 interpretable
attributes**, a history of **20 "seen" movies**, and a held-out pool of **40 "unseen"
movies** to recommend from. This is a clean, third-party benchmark with a built-in
train/test split.

This experiment measures whether — and how fast — the inference engine recovers each
user's preference from multi-turn feedback, and whether the **active (EIG) elicitation
policy** beats random querying and simple baselines on a benchmark it was never tuned
to.

## 2. Dataset summary (verified — see `test/explore_dataset.py`)

| Field | Shape / type | Meaning |
|---|---|---|
| `movie_attributes` | 8 strings | Attribute names: *Intellectual Depth, Pace, Dialogue Focus, Visual Details, Soundtrack Presence, Character Complexity, Realism Level, Emotional Intensity* |
| `user_preference_function` | 8 floats in `{0.0,…,0.9}` | **Ground-truth θ\***: weight per attribute |
| `seen_movies_names` | 20 strings | Interaction history (movies the user already reacted to) |
| `seen_movies_attribute_scores` | 20 × 8 floats in `[0.6, 3.0]` | Attribute vectors φ(d) for seen movies |
| `unseen_movies_names` | 40 strings | Held-out recommendation pool |
| `unseen_movies_attribute_scores` | 40 × 8 floats | Attribute vectors φ(d) for unseen movies |

**Split:** `test` only, 1000 rows. Each row is one self-contained user/puzzle.

**Utility model (verified):** utility is **linear** in attributes,
`u(d) = θ* · φ(d)`. The induced ranking is well-separated (utility spread ≈ 1.5 on
row 0, top item u≈4.94 vs bottom u≈3.36), so the correct ranking is recoverable in
principle. Movie *names* are synthetic ("The Sapphire Legacy") and carry **no**
semantic signal about the attributes — all information lives in the attribute vectors.

## 3. Key design decision: swap the embedder for native attributes

The current pipeline maps text → 384-dim MiniLM embedding and treats that as φ(d).
Here we **bypass `LMEmbedder`** and feed the dataset's 8-dim attribute vectors directly
as `item_embeddings`, with `dim=8`. This is the right move for two reasons:

1. **It isolates the inference core.** We test the actual scientific contribution —
   the variational sequential-update posterior (`inference.py`), the three likelihoods
   (`likelihoods.py`), and the EIG active selection (`active.py`) — against a real
   ground truth, instead of confounding it with the embedder.
2. **The names are uninformative.** Embedding "The Obsidian Throne" cannot recover
   "high Pace, low Realism," so an embedding-space run would be measuring noise.

`LatentPreferenceModel(item_embeddings=unseen_phi, dim=8, ...)` already accepts an
arbitrary embedding matrix and `dim`, so **no library changes are required.** We
optionally standardize each attribute column (z-score across the movie pool) so the
prior `N(0, I)` is well-matched; θ\* is recovered up to that affine map and we report
cosine similarity in the standardized space.

## 4. Task framing as a multi-turn dialogue

Each dataset row becomes one **dialogue episode**:

- **θ\*** := `user_preference_function` (the hidden preference the simulator holds).
- **Query pool** := the 20 **seen** movies (the items the user can give feedback on).
- **Recommendation / evaluation pool** := the 40 **unseen** movies (held out — never
  queried, only ranked). This gives genuine generalization, not memorization.
- Over `T` turns the system selects an action over the *seen* pool; the simulated user
  responds; the model updates its posterior `q(θ)=N(μ,Σ)`; we then score the posterior
  by ranking the *unseen* pool.

### User simulator (feedback generation)

The simulator holds θ\* and answers using the **same likelihoods the model assumes**
(this is the standard well-specified setting; §7 adds a misspecified stress test):

- **Pairwise** (`observe_pairwise`): shown movies *i, j*, picks *i* with probability
  `sigmoid((u_i − u_j)/τ)`, `u = θ*·φ`.
- **Listwise / choice** (`observe_choice`): shown a candidate set *S* (size 4), picks
  *i* with probability `softmax(u_S/τ)_i`.

Temperature `τ=0.1` matches the existing `UserSimulator`. Both feedback channels draw
items **only from the seen pool**.

### Action policies (the independent variable)

| Policy | Action selection | Source |
|---|---|---|
| **Active (EIG)** | Pick the pair / candidate set maximizing Expected Information Gain | `active.pairwise_eig`, `active.listwise_eig` |
| **Random** | Uniformly sample the pair / candidate set | baseline ablation |
| **Prior-only** | No queries (floor) | sanity floor |

Plus two **non-Bayesian reference baselines** ranking the unseen pool:

| Baseline | Estimate of θ |
|---|---|
| **Mean-of-liked** | average φ of every "chosen" seen movie observed so far |
| **Ridge / logistic fit** | point estimate fit to the accumulated pairwise/choice data |

These tell us how much the full variational + active machinery buys over cheap
heuristics on this benchmark.

## 5. Procedure

```
for row in sample(dataset, N):                 # e.g. N = 200 users
    theta_star = row.user_preference_function
    seen_phi   = standardize(row.seen_attr)    # 20 x 8   (query pool)
    unseen_phi = standardize(row.unseen_attr)  # 40 x 8   (eval pool)
    u_true     = unseen_phi @ theta_star       # ground-truth utilities on eval pool

    for policy in [active, random, prior_only, mean_of_liked, ridge]:
      for seed in seeds:                        # e.g. 5 seeds
        model = LatentPreferenceModel(unseen_phi, dim=8, prior_var=1.0)
        log metrics at turn 0 (prior)
        for t in 1..T:                          # T = 12 turns
            action = policy.select(seen_phi, model)      # pair or candidate set
            response = user_sim.respond(action, theta_star)
            model.observe_*(...)                          # ELBO update, prior<-posterior
            log metrics at turn t against u_true
    aggregate metrics over rows x seeds -> mean +/- 95% CI per turn
```

`T=12` turns, inner ELBO `steps=50, lr=5e-2, num_samples=16`, EIG with `64` posterior
samples (matching `experiment.py`). Candidate-set scoring is capped at 200 random sets
when exhaustive enumeration is too large (here C(20,4) is small enough to enumerate).

## 6. Metrics (all computed on the held-out unseen pool)

Per turn, against the ground-truth utility `u_true = unseen_phi · θ*`:

- **Top-1 accuracy** — is the model's #1 recommendation the true #1?
- **NDCG@5 / NDCG@10** — ranking quality with graded relevance from `u_true`.
- **Rank of true-best** — position of the true #1 in the model's ranking (1 = perfect).
- **Spearman ρ / Kendall τ** — full-ranking correlation with the ground truth.
- **Normalized regret** — `(u_true[true_best] − u_true[model_top1]) / spread`; the
  utility the user loses by following the recommendation. The most decision-relevant
  metric.
- **Cosine(μ, θ\*)** — recovery of the preference direction itself.
- **Posterior std of utilities** — calibration / convergence of uncertainty.

Reported as **mean ± 95% CI across users × seeds, as a function of turn `t`**.

## 7. Conditions & ablations

1. **Active vs Random vs baselines** (headline) — does EIG recover preferences in
   fewer turns? Headline number: turns-to-reach NDCG@10 ≥ 0.9.
2. **Feedback channel** — pairwise only vs choice(4) only vs mixed.
3. **Noise sweep** — `τ ∈ {0.05, 0.1, 0.3, 1.0}`: robustness to noisier users.
4. **Prior variance** — `prior_var ∈ {0.5, 1, 2}`: sensitivity to prior strength.
5. **Misspecification stress test** — make the simulator pick with a *non-linear*
   utility (e.g. `θ*·φ + 0.5·max(φ)`) while the model keeps its linear likelihood;
   measures robustness when the world is not exactly the assumed model.

## 8. Hypotheses & success criteria

- **H1 (recovery):** Active reaches **NDCG@10 ≥ 0.9** and **cosine(μ,θ\*) ≥ 0.8**
  within `T` turns on the unseen pool — the engine recovers real preferences, not just
  self-consistent ones.
- **H2 (active wins):** Active reaches any fixed NDCG@10 target in **strictly fewer
  turns** than Random (target: ≥30% fewer), and dominates Random at every turn `t`
  (non-overlapping CIs by mid-dialogue).
- **H3 (Bayesian value):** Active/Random beat Mean-of-liked and match-or-beat the
  Ridge point estimate, with **better-calibrated uncertainty** (posterior std tracks
  actual error).
- **H4 (robustness):** Performance degrades gracefully under higher τ and under the
  misspecified-utility stress test rather than collapsing.

A negative result (e.g. EIG ≈ Random here, or baselines matching the full model) is
itself a finding: it would say the active-elicitation advantage seen in the synthetic
setup does not transfer to an external benchmark.

## 9. Deliverables

- `test/explore_dataset.py` — dataset loader + schema/utility verification *(done)*.
- `test/run_experiment.py` — the harness in §5 (to be implemented; reuses
  `LatentPreferenceModel`, `active.*`, and the `experiment.py` metric/plot helpers).
- `test/results.json` — per-turn metrics for every (policy, condition, seed).
- Figures: convergence curves (NDCG@10, regret, cosine vs turn) per policy; turns-to-
  target bar chart; noise/misspecification sweeps.

## 10. Why this is a fair test of the current setup

- **External ground truth** the system never saw — no circular self-consistency.
- **Built-in generalization split** — query on 20 seen, evaluate on 40 unseen.
- **Interpretable 8-dim space** — we can read off *which* attributes are mis-estimated.
- **Reuses the system unchanged** — only the embedder is bypassed (a supported
  configuration: the model already accepts an arbitrary `item_embeddings`/`dim`), so
  results speak to the real inference and active-selection code, not a reimplementation.
```
