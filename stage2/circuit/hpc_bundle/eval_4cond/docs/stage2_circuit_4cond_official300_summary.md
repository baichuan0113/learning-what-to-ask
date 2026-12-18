# Stage 2 Circuit Decoding — four-condition official-300 evaluation (Job E4): summary

Generated 2026-09-11T16:50:07-0500. Plan: `stepbystep/stage2_circuit_official300_base_vs_elbo_eig_evaluation_plan.md` section 33 (job layout follows E70). Artifacts: `hpc_bundle/eval_4cond/` (code, scripts, docs, logs), `evaluation/configs/official300_4cond.yaml`, `outputs/stage2_circuit/{elbo_random,exact_bayes_eig}_llama31_8b_lora_seed0/` and `outputs/stage2_circuit/eval_official300_4cond_seed0/`.

Question: the ELBO+EIG-distilled 8B beats Base 0.920 vs 0.000. Which part of the Bayesian teacher carries that gain — its EIG query selection (ablated by ELBO+Random: same amortised posterior, random queries) or its ELBO posterior approximation (checked by Exact-Bayes+EIG: exact posterior, EIG queries)? Same 8B base, same LoRA recipe, same 3397/435 SFT episodes, same official 300 rows, one frozen evaluator.

## Slurm jobs

```text
D2 elbo_random_student      training   slurm 523045   (ELBO+Random teacher)
D1 elbo_eig_student         training   slurm 516310   (ELBO+EIG teacher)
D3 exact_bayes_eig_student  training   slurm 523046   (Exact-Bayes+EIG teacher)
E1 base + elbo_eig_student  official   slurm 516651   (two-condition evaluator; cross-check run)
E70 base + elbo_eig_student official   slurm 519561   (N-condition evaluator; SOURCE of the reused rows)
E4 elbo_random_student + exact_bayes_eig_student official   slurm ['523127']   (this run; Base / ELBO+EIG rows reused, verified)
```

## Teachers on the synthetic train episodes (3397 episodes; master trace report, frozen v1)

| Teacher | Success@12 | Success@18 | Bit Acc@18 | stable solve turn | exact-EIG optimal (t≤18) | mean exact-EIG regret (bits) |
|---|---:|---:|---:|---:|---:|---:|
| ELBO+Random | 0.257 | 0.730 | 0.975 | 16.93 | 0.284 | 0.309 |
| ELBO+EIG | 0.760 | 1.000 | 1.000 | 11.43 | 0.963 | 0.002 |
| Exact-Bayes+EIG | 0.770 | 1.000 | 1.000 | 11.38 | 1.000 | 0.000 |

## Students (identical D1 recipe: Llama-3.1-8B-Instruct, LoRA r32/α64 on 7 projections, 3 epochs, lr 2e-4, batch 16, seed 0)

| Job | Student | eval loss ep 1 / 2 / 3 | best eval loss | train loss (mean) | wall-clock | format smoke | adapter sha256 |
|---|---|---|---:|---:|---:|---|---|
| D2 | 8B ← ELBO+Random | 0.2080 / 0.2012 / 0.2001 | 0.2001 | 0.209 | 31.6 min | 8/8/8 | `30ca11fec792c7ee…` |
| D1 | 8B ← ELBO+EIG | 0.0985 / 0.0691 / 0.0608 | 0.0608 | 0.093 | 31.8 min | 8/8/8 | `1ef3b782b229b588…` |
| D3 | 8B ← Exact-Bayes+EIG | 0.1463 / 0.1305 / 0.1239 | 0.1239 | 0.146 | 31.7 min | 8/8/8 | `a6bcd75a7416e5d7…` |

## Official 300 (Job E4: one frozen evaluator, four conditions)

| Model | Teacher source | Success@18 | Bit Acc | Final Parse | Valid Query | Repeat | EIG Optimal | EIG Regret | rows from |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Base Llama-3.1-8B-Instruct | none | 0.000 | 0.380 | 0.677 | 0.909 | 0.000 | 0.239 | 0.355 | reused: E70 slurm 519561 |
| 8B ← ELBO+Random | ELBO+Random Bayesian teacher | 0.500 | 0.955 | 1.000 | 1.000 | 0.000 | 0.310 | 0.310 | this run (slurm 523127) |
| 8B ← ELBO+EIG | ELBO+EIG Bayesian teacher | 0.920 | 0.996 | 1.000 | 1.000 | 0.000 | 0.954 | 0.014 | reused: E70 slurm 519561 |
| 8B ← Exact-Bayes+EIG | Exact-Bayes+EIG teacher | 0.643 | 0.974 | 1.000 | 1.000 | 0.000 | 0.896 | 0.066 | this run (slurm 523127) |

Per inventory (Success@18 / Bit Acc):

| Model | 3/3/0 | 3/3/1 | 1/5/2 |
|---|---:|---:|---:|
| Base Llama-3.1-8B-Instruct | 0.000 / 0.300 | 0.000 / 0.393 | 0.000 / 0.448 |
| 8B ← ELBO+Random | 0.560 / 0.957 | 0.420 / 0.945 | 0.520 / 0.962 |
| 8B ← ELBO+EIG | 1.000 / 1.000 | 0.840 / 0.991 | 0.920 / 0.996 |
| 8B ← Exact-Bayes+EIG | 0.850 / 0.989 | 0.520 / 0.968 | 0.560 / 0.964 |

Paired comparisons (same 300 rows; exact McNemar on discordant pairs; paired bootstrap 95% CI):

| B vs A | B only | A only | both | neither | McNemar p | Success diff B−A [95% CI] | Bit Acc diff B−A [95% CI] | verdict |
|---|---:|---:|---:|---:|---:|---|---|---|
| 8B ← ELBO+Random vs Base Llama-3.1-8B-Instruct | 150 | 0 | 0 | 150 | 1.4e-45 | +0.500 [+0.443, +0.557] | +0.574 [+0.543, +0.606] | B > A |
| 8B ← ELBO+EIG vs Base Llama-3.1-8B-Instruct | 276 | 0 | 0 | 24 | 1.65e-83 | +0.920 [+0.887, +0.950] | +0.615 [+0.584, +0.647] | B > A |
| 8B ← Exact-Bayes+EIG vs Base Llama-3.1-8B-Instruct | 193 | 0 | 0 | 107 | 1.59e-58 | +0.643 [+0.590, +0.697] | +0.593 [+0.562, +0.625] | B > A |
| 8B ← ELBO+EIG vs 8B ← ELBO+Random | 143 | 17 | 133 | 7 | 5.33e-26 | +0.420 [+0.350, +0.487] | +0.041 [+0.035, +0.048] | B > A |
| 8B ← Exact-Bayes+EIG vs 8B ← ELBO+Random | 94 | 51 | 99 | 56 | 0.000446 | +0.143 [+0.067, +0.220] | +0.019 [+0.012, +0.027] | B > A |
| 8B ← Exact-Bayes+EIG vs 8B ← ELBO+EIG | 9 | 92 | 184 | 15 | 1.82e-18 | -0.277 [-0.333, -0.217] | -0.022 [-0.026, -0.017] | B < A |

### Key contrasts (Success@18, paired 95% CI, one seed, greedy)

- **value of EIG query selection (ELBO+EIG − ELBO+Random, same posterior):** 0.920 vs 0.500; difference +0.420 [+0.350, +0.487], McNemar p = 5.33e-26 → B > A.
- **cost of the ELBO posterior approximation (Exact-Bayes+EIG − ELBO+EIG, same query rule):** 0.643 vs 0.920; difference -0.277 [-0.333, -0.217], McNemar p = 1.82e-18 → B < A.
- **exact posterior + EIG vs amortised posterior + random queries:** 0.643 vs 0.500; difference +0.143 [+0.067, +0.220], McNemar p = 0.000446 → B > A.
- **ELBO+Random student vs Base:** 0.500 vs 0.000; difference +0.500 [+0.443, +0.557], McNemar p = 1.4e-45 → B > A.
- **ELBO+EIG student vs Base:** 0.920 vs 0.000; difference +0.920 [+0.887, +0.950], McNemar p = 1.65e-83 → B > A.
- **Exact-Bayes+EIG student vs Base:** 0.643 vs 0.000; difference +0.643 [+0.590, +0.697], McNemar p = 1.59e-58 → B > A.

### Teacher (synthetic train) → student (official 300)

| Student | teacher Success@18 | student Success@18 | teacher EIG-optimal | student EIG-optimal | teacher EIG regret | student EIG regret |
|---|---:|---:|---:|---:|---:|---:|
| 8B ← ELBO+Random | 0.730 | 0.500 | 0.284 | 0.310 | 0.309 | 0.310 |
| 8B ← ELBO+EIG | 1.000 | 0.920 | 0.963 | 0.954 | 0.002 | 0.014 |
| 8B ← Exact-Bayes+EIG | 1.000 | 0.643 | 1.000 | 0.896 | 0.000 | 0.066 |

### Reused conditions (Base, ELBO+EIG): provenance and reproduction

| Condition | E1 516651 Success@18 / Bit Acc | E70 519561 (source) | E4 (reused copy) | fresh E4 smoke rows == reused rows |
|---|---:|---:|---:|---|
| Base Llama-3.1-8B-Instruct | 0.000 / 0.380 | 0.000 / 0.380 | 0.000 / 0.380 | PASS (4/4) |
| 8B ← ELBO+EIG | 0.920 / 0.996 | 0.920 / 0.996 | 0.920 / 0.996 | PASS (4/4) |

The reused rows were generated by byte-identical evaluator code under the same rows / prompt / base model / adapter / decoding config (verification recorded in each `<condition>/reuse_manifest.json`); no model was re-run for them beyond the 4-row smoke reproduction check.

## Controlled-design confirmation

```text
same 8B base checkpoint                             : PASS
same LoRA / training recipe (config diff ⊆ allowed) : PASS
same SFT trajectory count (3397 / 435)              : PASS
same synthetic episodes for every teacher           : PASS
same official 300 rows                              : PASS
same evaluation prompt                              : PASS
same evaluation decoding/scorer (4 run_meta)        : PASS
same evaluator code as E70/E1 (sha256)              : PASS
reused rows verified + smoke-reproduced             : PASS
```

Notes: one training seed per student and deterministic greedy evaluation; no seed-robustness claim is made. Eval loss during training measures how predictable each teacher's action sequence is, not its task quality. Both orderings between distilled students are valid outcomes; no gate encodes an expected winner.
