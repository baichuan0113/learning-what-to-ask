# Section 2.1 validation — MTP Circuit Decoding (discrete latent state)

Second Stage-1A validation of the ELBO + EIG teacher, this time on the
**Circuit Decoding** subset of `arianhosseini/mt_puzzles` — the companion to
the movie-recommendation study in `../summary.md`, with one deliberate change:
the hidden state is **discrete** (a joint Boolean truth table) instead of a
continuous preference vector, so the variational family is a **categorical
distribution over an enumerated hypothesis set** rather than a mean-field
Gaussian. Everything else (query → environment response → belief update →
evaluation, the sequential ELBO recipe, EIG/BALD query selection, the paired
oracle comparison) is kept identical in structure. The implementation follows
`circuit_decoding_elbo_eig_experiment.md` (the research plan in this folder).

## The benchmark as published

All **300 episodes** of the `circuit_decoding` split. Every episode hides
three Boolean circuits A, B, C over the same three binary inputs
(x0, x1, x2), so the ground truth is a **24-bit joint truth table**
(`circuit_joint_lookup`, row index i = 4·x0 + 2·x1 + x2, circuit-major).
What the agent is told is only the public *gate inventory* (`components`,
e.g. AND = 1, OR = 5, NOT = 2 in total across the three circuits), the number
of circuits and inputs, and the interaction history. The symbolic circuits and
the lookup string are private to the simulator and the evaluator.

Interaction protocol (MTP paper, arXiv:2508.10142, Table 2 and the task
prompt): one query per turn of the form "circuit c on input x", answered
deterministically with a single bit by the rule-based simulator
(`CircuitDecoderRuleBasedUserSimulator`); an **18-query budget** followed by
one final turn that must submit the complete truth tables of all three
circuits; scoring is exact match, no partial credit. There are exactly
3 × 2³ = 24 distinct queries, so we run all 24 (complete curve) and report
**Success@18** as the benchmark number. For scale, the paper reports 32.2 %
success for Gemini 2.5 Pro (using 10.5 of 19 turns on average) and 7.2 % /
4.1 % for the two Flash models.

Only three gate inventories occur (100 episodes each):

| Inventory (AND/OR/NOT) | episodes | valid joint hypotheses K | prior entropy log₂K |
|---|---|---|---|
| 3 / 3 / 0 | 100 | 252 | 8.0 bits |
| 3 / 3 / 1 | 100 | 3924 | 11.9 bits |
| 1 / 5 / 2 | 100 | 2886 | 11.5 bits |

## Hypothesis space (the critical implementation step)

`circuit_hypotheses.py` builds H_valid from the **public rules only**, never
from the 300 dataset lookups (plan §40–43). The circuit grammar was inferred
from all 900 published circuits and matches the paper's layered generator
(at each layer either two signals are combined by an AND/OR gate or one signal
is inverted by a NOT, the rest are carried forward): one circuit is a binary
tree over one copy each of x0, x1, x2 in any order (hence exactly two binary
gates per circuit and six in total), NOT gates may sit on any node — leaf,
inner gate or root — and may stack. For an inventory (A, O, N) we enumerate
every ordered allocation of the gates to the three circuits, every tree shape,
leaf permutation, gate assignment and NOT placement, evaluate each circuit to
an 8-bit table, take the product over the three circuits, and **deduplicate on
the joint 24-bit table** so functionally equivalent programs are one
hypothesis (plan §41). Pools are cached per inventory (plan §42); enumeration
takes < 0.1 s. Two checks are asserted for every episode before it is used:
the published symbolic circuits reproduce `circuit_joint_lookup`, and the
ground truth is a member of its pool (300/300 pass).

Single-circuit function counts by per-circuit gate triple (AND, OR, NOT):
(0,2,0) 1 · (1,1,0) 6 · (2,0,0) 1 · (0,2,1) 7 · (1,1,1) 30 · (2,0,1) 7 ·
(0,2,2) 19 · (1,1,2) 32.

The prior over H_valid is **uniform over functionally distinct joint tables**
(plan §24). The generator's own distribution over tables is not uniform
(e.g. 82/100 of the NOT = 0 episodes give every circuit one AND and one OR,
against 216/252 = 86 % of that pool), so both the ELBO and the oracle are
slightly mis-specified in the same way; we did not tune the prior to the data.

## Models

All three models share the episode, the hypothesis pool and prediction matrix
`pred[k, a] ∈ {0,1}` (K × 24), the action space, the interaction budget, and
the random seed. Every query may be asked at most once.

**ELBO + EIG (the teacher).** Categorical variational posterior
q_t = softmax(λ_t), λ_t ∈ ℝ^K, initialised uniform. After observing
(a_t, y_t) the logits are warm-started at the previous posterior
(λ_t ← log q_{t−1}) and optimised with Adam (lr 0.05, **80 steps**) on the
sequential ELBO

    L_t = E_{q_t}[ log p_ε(y_t | θ, a_t) ] − β · KL(q_t ‖ q_{t−1}),   β = 1,

with the softened deterministic likelihood p_ε = 1 − ε if pred[θ, a_t] = y_t
else ε, **ε = 0.01** (plan §18–19, §29). Because H_valid is enumerated the
expectation is a K-term sum, so there is no Monte-Carlo noise; the optimised
posterior is frozen and becomes the next prior, exactly as in the Gaussian
ELBO of the movie experiment. Query selection is max-EIG under q_t:
EIG(a) = H[p_t(y | a)] − E_q H[p(y | θ, a)], where p_t(y = 1 | a) =
Σ_k q_t(θ_k)·((1−ε)·pred[k,a] + ε·(1−pred[k,a])) and the conditional entropy
is the constant H(ε). The final answer is the MAP hypothesis' truth table.

**ELBO + Random.** Identical posterior, optimiser, hyper-parameters and
seed; the query is drawn uniformly from the not-yet-asked actions.

**Exact Bayes + EIG (oracle).** Exact posterior over the same H_valid with a
uniform prior and the noiseless 0/1 likelihood (refuted hypotheses get exactly
zero mass), and exact EIG = H[Σ_k w_k·pred[k,a]] (the conditional entropy is
zero). It does **not** know θ*; it is an oracle for inference and scoring, not
for the answer. Note that for a deterministic binary channel max-EIG is
generalised binary search — "ask the query whose answer splits the posterior
mass most evenly" — and *uncertainty sampling coincides with EIG*, so the
"ELBO + Uncertainty" row of the movie study is not a distinct method here.

**Tie-breaking and MAP.** With 0/1 predictions many queries share the maximal
EIG and many hypotheses share the maximal posterior mass, so *all* argmaxes
(EIG for every policy, MAP for every model) break ties uniformly at random
with the episode seed (tolerance 1e-9 in bits / 1e-9 relative in mass).
Without this the oracle would systematically favour circuit A and the
lowest-sorted hypothesis.

**Shadow diagnostics.** Every run also maintains an exact posterior on its
own query history. This yields, per turn, the version-space size (number of
hypotheses consistent with the data), the total-variation distance
TV(q_t, p_t^exact), the mass q_t leaks onto already-refuted hypotheses, and
for the query chosen at each turn its exact EIG, whether it attains the exact
maximum (**oracle agreement**) and the shortfall (**exact-EIG regret**, in
bits) — plan §36.

## How the experiment was run

```
# main grid: 300 episodes x 5 seeds x {ELBO+EIG, ELBO+Random, oracle}, 24 queries
.venv/bin/python distilling_paper/section2.1/circuit/circuit_validation.py \
    --workers 8 --out distilling_paper/section2.1/circuit/results_circuit.json
# ELBO ablations (ELBO rows only; same seeds/episodes)
... --models elbo_eig,elbo_random --inner-steps 20  --out results_circuit_abl_steps20.json
... --models elbo_eig,elbo_random --inner-steps 320 --out results_circuit_abl_steps320.json
... --models elbo_eig,elbo_random --eps 0.1         --out results_circuit_abl_eps0.1.json
... --models elbo_eig,elbo_random --eps 0.001       --out results_circuit_abl_eps0.001.json
# tables / figures used below
.venv/bin/python distilling_paper/section2.1/circuit/report_tables.py
.venv/bin/python distilling_paper/section2.1/circuit/make_figures.py
```

Seeds are paired: run (episode u, seed s) uses seed 10 000·u + s for every
method, so all comparisons are paired over 1 500 runs per method (300 × 5).
The main grid (4 500 runs, 24 turns each) took **95 s** on 8 worker
processes; one ELBO episode costs 0.25 s (24 updates × 80 Adam steps over
K ≤ 3 924 logits), one exact-Bayes episode 3 ms. Console output is in
`circuit_run.log` (and `circuit_run_abl_*.log`).

**Everything is recorded.** `results_circuit.json` holds, for every run and
every turn t = 0…24, the seven state metrics below and the three per-query
diagnostics, the ELBO value after each update, the wall time, and the full
transcript `interactions = [[action, answer], …]` with action a = 8·c + i
(c = circuit A/B/C, i = 4·x0 + 2·x1 + x2). `report_tables.py` prints any
transcript in readable form (example at the end of this file).

## Metrics (all recorded after every query; t = 0 is the prior)

- **Success** — the MAP joint truth table equals θ* (the benchmark's exact
  match; primary metric; chance = 1/K ≈ 0.0003–0.004).
- **Bitwise accuracy** — fraction of the 24 MAP bits that are correct
  (smooth version of success).
- **Posterior mass on θ\*** — q_t(θ*) (ELBO) or p_t(θ*) (oracle).
- **Posterior entropy** in bits; **consistent hypotheses** = version-space
  size |V_t| (exact, on the run's own history).
- **TV(q_t, exact)** — approximation error of the ELBO posterior.
- **Solve turn** — first query count after which the MAP table is correct
  *and stays correct* through turn 24 (a stricter, tie-robust version of
  plan §35.5); "solved within 18" is the benchmark-style success.
- **Oracle agreement / exact-EIG regret** — per chosen query, against the
  exact-EIG maximiser on the same history.

## Results at the MTP budget (mean ± SEM over 1 500 runs)

| Metric | ELBO + EIG | ELBO + Random | Exact Bayes + EIG Oracle |
|---|---|---|---|
| Success@6 ↑ | 0.09 ± 0.01 | 0.03 ± 0.00 | 0.09 ± 0.01 |
| Success@12 ↑ | **0.78 ± 0.01** | 0.25 ± 0.01 | 0.76 ± 0.01 |
| Success@18 ↑ **(MTP budget)** | **1.00 ± 0.00** | 0.70 ± 0.01 | **1.00 ± 0.00** |
| Success@24 ↑ | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| Bitwise acc.@18 ↑ | 1.000 ± 0.000 | 0.972 ± 0.001 | 1.000 ± 0.000 |
| Posterior mass on θ*@18 ↑ | 0.97 ± 0.00 | 0.62 ± 0.01 | 1.00 ± 0.00 |
| Posterior entropy (bits)@18 ↓ | 0.25 ± 0.01 | 1.59 ± 0.02 | 0.00 ± 0.00 |
| Consistent hypotheses@18 ↓ | 1.00 ± 0.00 | 1.87 ± 0.03 | 1.00 ± 0.00 |
| TV(q_t, exact posterior)@18 ↓ | 0.027 ± 0.001 | 0.123 ± 0.002 | 0 |
| Solve turn (queries to stable recovery) ↓ | **11.02 ± 0.06** | 17.12 ± 0.09 | **10.95 ± 0.06** |
| Solved within 18 queries ↑ | 1.00 ± 0.00 | 0.60 ± 0.01 | 1.00 ± 0.00 |
| Query agreement with exact-EIG (t ≤ 18) ↑ | 0.98 ± 0.00 | 0.30 ± 0.00 | 1 |
| Exact-EIG regret per query, bits (t ≤ 18) ↓ | 0.001 ± 0.000 | 0.329 ± 0.003 | 0 |
| Wall time per episode (s) | 0.252 | 0.242 | 0.003 |

Per-turn exact recovery (success rate after t queries):

| Queries | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 22 | 24 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ELBO + EIG | 0.00 | 0.01 | 0.02 | 0.09 | 0.21 | 0.42 | 0.78 | 0.96 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| ELBO + Random | 0.00 | 0.00 | 0.01 | 0.03 | 0.07 | 0.14 | 0.25 | 0.38 | 0.53 | 0.70 | 0.87 | 0.98 | 1.00 |
| Exact Bayes + EIG Oracle | 0.00 | 0.01 | 0.02 | 0.09 | 0.20 | 0.44 | 0.76 | 0.96 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Per-turn bitwise accuracy of the MAP table:

| Queries | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 22 | 24 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ELBO + EIG | 0.65 | 0.69 | 0.76 | 0.82 | 0.88 | 0.94 | 0.98 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| ELBO + Random | 0.65 | 0.69 | 0.74 | 0.78 | 0.82 | 0.86 | 0.90 | 0.93 | 0.95 | 0.97 | 0.99 | 1.00 | 1.00 |
| Exact Bayes + EIG Oracle | 0.65 | 0.69 | 0.75 | 0.82 | 0.88 | 0.94 | 0.98 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Per-turn posterior entropy (bits; the oracle's is log₂|V_t|):

| Queries | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 22 | 24 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ELBO + EIG | 10.47 | 9.01 | 7.46 | 5.90 | 4.45 | 3.09 | 1.84 | 0.95 | 0.48 | 0.25 | 0.17 | 0.16 | 0.16 |
| ELBO + Random | 10.47 | 9.24 | 8.03 | 6.92 | 5.81 | 4.80 | 3.87 | 3.04 | 2.27 | 1.59 | 1.02 | 0.54 | 0.16 |
| Exact Bayes + EIG Oracle | 10.47 | 8.68 | 6.79 | 4.92 | 3.20 | 1.64 | 0.55 | 0.08 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

By gate inventory (difficulty = prior entropy):

| Inventory (AND/OR/NOT) | K | bits | Metric | ELBO + EIG | ELBO + Random | Oracle |
|---|---|---|---|---|---|---|
| 3/3/0 | 252 | 8.0 | Success@12 | 0.88 ± 0.01 | 0.32 ± 0.02 | 0.87 ± 0.01 |
| 3/3/0 | 252 | 8.0 | Success@18 | 1.00 | 0.73 ± 0.02 | 1.00 |
| 3/3/0 | 252 | 8.0 | Solve turn | 9.33 ± 0.12 | 16.25 ± 0.18 | 9.22 ± 0.12 |
| 3/3/1 | 3924 | 11.9 | Success@12 | 0.63 ± 0.02 | 0.18 ± 0.02 | 0.58 ± 0.02 |
| 3/3/1 | 3924 | 11.9 | Success@18 | 1.00 | 0.67 ± 0.02 | 1.00 |
| 3/3/1 | 3924 | 11.9 | Solve turn | 12.28 ± 0.07 | 17.79 ± 0.13 | 12.31 ± 0.07 |
| 1/5/2 | 2886 | 11.5 | Success@12 | 0.82 ± 0.02 | 0.25 ± 0.02 | 0.84 ± 0.02 |
| 1/5/2 | 2886 | 11.5 | Success@18 | 1.00 | 0.69 ± 0.02 | 1.00 |
| 1/5/2 | 2886 | 11.5 | Solve turn | 11.46 ± 0.06 | 17.32 ± 0.14 | 11.33 ± 0.06 |

Solve-turn distribution (queries to stable exact recovery):

| Method | mean | median | 25 % | 75 % | 90 % | max | runs unsolved at 18 |
|---|---|---|---|---|---|---|---|
| ELBO + EIG | 11.02 | 11 | 10 | 13 | 14 | 16 | 0 / 1500 |
| ELBO + Random | 17.12 | 18 | 15 | 20 | 21 | 23 | 607 / 1500 |
| Exact Bayes + EIG Oracle | 10.95 | 11 | 10 | 13 | 14 | 16 | 0 / 1500 |

Figures: `fig_circuit_curves.png` (six diagnostic curves vs. queries),
`fig_circuit_by_inventory.png` (success curve per inventory),
`fig_circuit_ablation.png` (ELBO optimisation budget / softening).

## ELBO ablations (approximation quality vs. optimisation budget)

Same 300 episodes × 5 seeds, ELBO rows only, varying the Adam budget per
update and the likelihood softening ε (everything else fixed). "Peak leaked
mass" is the largest per-turn mean of the ELBO mass sitting on hypotheses
already refuted by the data; TV and entropy are at t = 12; agreement / regret
are per chosen query over t ≤ 18. A structural fact makes the diagnostics
easy to read: every hypothesis consistent with all answers so far receives
*identical* ELBO updates, so q_t restricted to the version space is exactly
uniform — the exact posterior — and the entire approximation error is the
mass still parked on refuted hypotheses. Hence TV(q_t, p_t) = leaked mass
exactly, in every configuration, and the MAP is always a consistent
hypothesis.

| ELBO config (ELBO + EIG rows) | Success@12 | Success@18 | Solve turn | H(q)@12 bits | peak leaked mass | TV@12 | Oracle agreement | Regret bits/query | s / episode |
|---|---|---|---|---|---|---|---|---|---|
| **80 steps, ε = 0.01 (default)** | 0.78 ± 0.01 | 1.00 | 11.02 ± 0.06 | 1.84 | 0.19 (t = 11) | 0.17 | 0.98 | 0.001 | 0.25 |
| 20 steps, ε = 0.01 | 0.64 ± 0.01 | 1.00 | 11.72 ± 0.07 | 5.15 | 0.59 (t = 9) | 0.58 | 0.86 | 0.036 | 0.08 |
| 320 steps, ε = 0.01 | 0.77 ± 0.01 | 1.00 | 11.02 ± 0.06 | 1.24 | 0.09 (t = 11) | 0.08 | 0.99 | 0.000 | 0.96 |
| 80 steps, ε = 0.1 | 0.68 ± 0.01 | 1.00 | 11.55 ± 0.07 | 4.10 | 0.48 (t = 11) | 0.47 | 0.89 | 0.024 | 0.25 |
| 80 steps, ε = 0.001 | 0.77 ± 0.01 | 1.00 | 11.03 ± 0.06 | 1.56 | 0.14 (t = 11) | 0.13 | 0.98 | 0.001 | 0.25 |
| Exact Bayes + EIG (reference) | 0.76 ± 0.01 | 1.00 | 10.95 ± 0.06 | 0.55 | 0 | 0 | 1 | 0 | 0.003 |

ELBO + Random is bit-for-bit identical in every configuration (Success@18 =
0.70 ± 0.01, solve turn 17.12): its query sequence is fixed by the seed, and
the ELBO's MAP always lies inside the version space, so the posterior's
quality never changes the *answer*, only the *questions*.

## Takeaways

- **The variational teacher is indistinguishable from exact Bayes on this
  task.** ELBO + EIG needs 11.02 ± 0.06 queries to lock in the truth table
  against the oracle's 10.95 ± 0.06 (paired difference +0.07 ± 0.06 queries;
  the ELBO is faster in 36 % of runs, tied in 26 %, slower in 38 %), matches
  its success curve point-for-point (0.42 / 0.78 / 0.96 vs 0.44 / 0.76 / 0.96
  at 10 / 12 / 14 queries) and, like the oracle, solves **100 % of the
  1 500 runs within the 18-query MTP budget** (worst case 16 queries).
- **The policy is what matters, and it is robust to posterior error.** The
  ELBO posterior is visibly cruder than the exact one in the middle of the
  dialogue — it carries 1–1.5 extra bits of entropy (5.9 vs 4.9 at t = 6,
  1.8 vs 0.6 at t = 12), leaks up to 19 % of its mass onto hypotheses the
  data have already refuted (peak at t ≈ 11), and sits at TV ≈ 0.19 from the
  exact posterior — yet the query it picks attains the exact-EIG maximum
  97.8 % of the time, with a mean regret of 0.001 bits (0.045 bits on the
  2 % of turns where it disagrees). Softened, under-optimised probabilities
  still rank "which query splits the mass most evenly" correctly. This is the
  property a distillation teacher needs: the target of distillation is the
  query policy and the final MAP answer, not the calibrated posterior.
- **Active selection is worth ~6 queries.** Random querying needs
  17.1 ± 0.1 queries and has not pinned down 40 % of the runs at the budget
  (guessing among the 1–2 surviving candidates still gives Success@18 =
  0.70), whereas EIG is done at 11.0 — a paired saving of 6.1 ± 0.1 queries,
  faster in 93 % of runs. The mechanism is visible in the per-query
  information: over the first 12 queries EIG extracts 0.83 bits per answer,
  random only 0.63 (exact-EIG regret 0.33 bits per query), so random needs
  about a third more queries for the same evidence and its version space
  shrinks correspondingly slower: 124 → 10 → 1.9 consistent hypotheses at
  t = 6 / 12 / 18, against 46 → 1.8 → 1 for EIG, which is down to a single
  candidate by t = 15.
- **Both EIG policies run at the information-theoretic limit.** With a
  binary answer each query yields at most 1 bit, so log₂K queries is a lower
  bound on the expected solve turn: 8.0 / 11.9 / 11.5 bits for the three
  inventories against measured 9.2 / 12.3 / 11.3 queries for the oracle
  (9.3 / 12.3 / 11.5 for ELBO + EIG). The overhead of ~1 query is the cost of
  imperfect 50/50 splits late in the dialogue (0.95 bits per query at t = 4,
  0.63 at t = 11) plus the stable-solve criterion. Hardness here is purely
  prior entropy: the NOT = 1 inventory (K = 3 924) is the hardest for every
  method, not the inventory with the most NOT gates.
- **Where the (small) approximation gap comes from, and when it would start
  to matter.** The categorical family contains the exact posterior, so the
  ELBO's error is optimisation error plus ε-softening and nothing else. With
  80 Adam steps at lr 0.05 the logits can move at most ≈ 4 nats per update,
  slightly less than the log(0.99/0.01) = 4.6 nats one observation asks for,
  which is exactly why refuted hypotheses keep a little mass for a few turns
  (the 0.19 peak). Cutting the budget to 20 steps triples that leak (0.59),
  puts the posterior at TV ≈ 0.6 from the exact one and drops query agreement
  to 86 % — and yet costs only 0.7 extra queries (11.7 vs 11.0) with 100 %
  recovery within the budget intact; ε = 0.1 behaves the same way (+0.5
  queries). Going the other way (320 steps, or ε = 0.001) halves the
  posterior error (TV 0.08–0.13) but changes nothing at the policy level
  (solve turn 11.02, agreement 99 %). Posterior error therefore shows up
  first as excess entropy, then as slightly suboptimal queries, and only at
  TV ≳ 0.5 as lost queries; the default sits on the flat part of that curve,
  and 4× more compute buys nothing the teacher's *behaviour* can use.
- **Relative to the LLM results on the same benchmark**, even ELBO + Random
  (70 % exact recovery within 18 queries) is well above Gemini 2.5 Pro's
  32.2 %, and the teacher/oracle reach 100 %: for an agent that keeps a
  consistent hypothesis set the task is information-limited, not
  reasoning-limited. That leaves a large, measurable headroom for a distilled
  student that imitates the teacher's queries and MAP answers, and a clean
  scalar target (queries-to-solve, 11 vs 17 vs ∞) for scoring it.
- **Caveats.** (i) The environment is noiseless, so the ε-softening is a
  numerical device rather than a noise model; robustness to answer noise was
  not tested. (ii) Unlike the movie task the exact oracle is *cheaper* than
  the ELBO here (K ≤ 4 k hypotheses; 3 ms vs 0.25 s per episode) — the
  point of the ELBO row is that it is the same variational machinery as the
  continuous case, not that it saves compute. (iii) Because the categorical
  family contains the exact posterior, the remaining ELBO–oracle gap is pure
  optimisation error plus likelihood softening (see the ablations); there is
  no family-mismatch term as in the Gaussian case. (iv) Prior: uniform over
  functionally distinct tables, not the generator's distribution.

## A recorded transcript

Episode row 0 (dataset key 200), inventory AND/OR/NOT = 1/5/2, K = 2 886.
Hidden circuits (never shown to the agent): A = ¬(x2 ∨ (x0 ∨ x1)),
B = x1 ∨ (x2 ∨ ¬x0), C = x1 ∧ (x0 ∨ x2); joint lookup
`10000000 11110111 00010011`. ELBO + EIG, seed 0 (`report_tables.py`):

```
 t     query  ans  |V_t|  H(q) bits   q(θ*)  MAP ok  bit acc
 1  A(0,0,0)   1    1268      10.52   0.001      no    0.500
 2  A(0,1,0)   0     614       9.63   0.002      no    0.750
 3  A(0,1,1)   0     322       8.71   0.003      no    0.667
 4  A(1,1,1)   0     163       7.73   0.006     yes    1.000
 5  C(0,0,1)   0      74       6.75   0.012      no    0.667
 6  B(0,1,0)   1      34       6.02   0.026      no    0.833
 7  C(1,0,1)   0      16       4.88   0.055      no    0.750
 8  C(0,1,1)   1       7       4.14   0.117      no    0.833
 9  C(0,1,0)   0       3       3.14   0.263      no    0.917
10  B(1,0,0)   0       2       2.10   0.426      no    0.917
11  B(0,0,1)   1       1       1.09   0.859     yes    1.000   <- solved
12  A(1,0,0)   0       1       0.86   0.887     yes    1.000
 …  (remaining 12 queries only sharpen q(θ*) to 0.991)
```

Eleven answers, each halving the consistent set (1268 → 614 → 322 → 163 →
74 → 34 → 16 → 7 → 3 → 2 → 1), identify the 24-bit table; the MAP is
correct once by chance at t = 4 (1 of 163 candidates) and becomes stable at
t = 11. The exact oracle on the same episode also solves it at t = 11 with a
different but equally informative query order (`report_tables.py` prints it).

## Files

- `circuit_hypotheses.py` — circuit grammar, exhaustive enumeration of
  H_valid per gate inventory, dataset loading with the two coverage checks.
- `circuit_validation.py` — environment, categorical sequential ELBO, exact
  Bayes, EIG / random policies, shadow diagnostics, paired multi-seed runner
  with full interaction recording, console summary.
- `report_tables.py` — the markdown tables above and readable transcripts.
- `episode_walkthrough.py` → `episode_walkthrough.md` — a fully worked
  single episode (row 109): belief, EIG of every candidate query, tie-break,
  answer, exact update, ELBO optimisation trace vs. its closed-form optimum,
  and all metrics, turn by turn; the replay is checked against the recorded
  run.
- `make_figures.py` — the three figures.
- `results_circuit.json` (+ `results_circuit_abl_*.json`) — every metric,
  diagnostic and interaction for every run; `circuit_run*.log` — console
  output of each run.
