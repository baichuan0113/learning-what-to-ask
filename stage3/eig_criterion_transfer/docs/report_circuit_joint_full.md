# Stage 3b option 1: MW -> Circuit held-out (300 rows) + source checks

Generated 2026-09-17T23:51:40-0500 from `outputs/eval/circuit_joint_rows300/results.json`.  Metrics on the contrast examples (EIG spread >= 1e-3); Top-1 is tie-aware; normalized EIG regret = (g_max - g_chosen) / (g_max - g_min) is the primary cross-task metric; NDCG@8 on min-max EIG relevance; pairwise = fraction of candidate pairs (|dEIG| > tol) ordered like the EIG.  Paired contrasts: episode-clustered bootstrap (10,000 resamples), 95 % percentile CI, two-sided bootstrap p.

## Table 1 — source validation manipulation check (plan section 20)

| Model | source_movie_val: norm regret ↓ / Top-1 ↑ / NDCG ↑ / max letter share | source_word_val: norm regret ↓ / Top-1 ↑ / NDCG ↑ / max letter share |
|---|---|---|
| Base Llama-3.1-8B-Instruct | 0.474 / 0.134 / 0.816 / 0.344 | 0.395 / 0.216 / 0.845 / 0.248 |
| JOINT policy + Shuffled-EIG ranking (MW_to_C; control) | 0.466 / 0.129 / 0.815 / 0.772 | 0.436 / 0.177 / 0.831 / 0.966 |
| JOINT policy + Soft-EIG ranking (MW_to_C; primary) | 0.227 / 0.453 / 0.907 / 0.165 | 0.141 / 0.454 / 0.947 / 0.166 |
| Track C S3A-c student (policy only) | 0.449 / 0.174 / 0.821 / 0.339 | 0.377 / 0.210 / 0.850 / 0.215 |
| Stage-2 in-domain circuit ELBO+EIG student (ceiling reference) | 0.457 / 0.133 / 0.818 / 0.448 | 0.397 / 0.192 / 0.841 / 0.505 |
| JOINT policy + Hard-EIG ranking (MW_to_C) | 0.457 / 0.128 / 0.816 / 0.821 | 0.434 / 0.177 / 0.834 / 0.870 |

## Table 2 — held-out EIG criterion transfer on `heldout_circuit` (rows < 300)

| Model | n | Top-1 ↑ | norm regret ↓ | NDCG@8 ↑ | pairwise ↑ | raw regret ↓ | EIG-history states: norm regret | random-history states: norm regret | max letter share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base Llama-3.1-8B-Instruct | 3660 | 0.336 | 0.457 | 0.802 | 0.486 | 0.3381 | 0.480 | 0.441 | 0.380 |
| JOINT policy + Shuffled-EIG ranking (MW_to_C; control) | 3660 | 0.363 | 0.418 | 0.812 | 0.503 | 0.3163 | 0.439 | 0.404 | 0.919 |
| JOINT policy + Soft-EIG ranking (MW_to_C; primary) | 3660 | 0.289 | 0.509 | 0.793 | 0.471 | 0.3494 | 0.580 | 0.460 | 0.430 |
| Track C S3A-c student (policy only) | 3660 | 0.307 | 0.500 | 0.783 | 0.441 | 0.3737 | 0.515 | 0.489 | 0.472 |
| Stage-2 in-domain circuit ELBO+EIG student (ceiling reference) | 3660 | 0.449 | 0.337 | 0.850 | 0.609 | 0.2474 | 0.352 | 0.326 | 0.535 |
| JOINT policy + Hard-EIG ranking (MW_to_C) | 3660 | 0.366 | 0.410 | 0.813 | 0.503 | 0.3109 | 0.426 | 0.400 | 0.866 |

Chance Top-1 on this bank (mean fraction of tied-optimal candidates): 0.361; low-contrast sets excluded: 1140.

## Table 3 — paired contrasts on `heldout_circuit` (B − A)

| B − A | examples / episodes | Δ norm regret ↓ | Δ Top-1 ↑ | Δ NDCG ↑ | Δ pairwise ↑ |
|---|---:|---|---|---|---|
| joint_soft - base | 3660 / 300 | +0.052 [+0.033, +0.071] (p 0.0001) | -0.047 [-0.065, -0.029] (p 0.0001) | -0.009 [-0.014, -0.004] (p 0.0002) | -0.015 [-0.027, -0.003] (p 0.0102) |
| joint_soft - joint_shuffled | 3660 / 300 | +0.091 [+0.068, +0.114] (p 0.0001) | -0.075 [-0.096, -0.054] (p 0.0001) | -0.019 [-0.026, -0.013] (p 0.0001) | -0.033 [-0.049, -0.016] (p 0.0002) |
| joint_shuffled - base | 3660 / 300 | -0.039 [-0.061, -0.016] (p 0.0008) | +0.028 [+0.006, +0.050] (p 0.0116) | +0.010 [+0.004, +0.017] (p 0.0016) | +0.017 [+0.006, +0.029] (p 0.0054) |
| joint_soft - trackc_s3a | 3660 / 300 | +0.009 [-0.010, +0.029] (p 0.363) | -0.019 [-0.036, -0.001] (p 0.0434) | +0.010 [+0.005, +0.015] (p 0.0001) | +0.029 [+0.017, +0.042] (p 0.0001) |
| trackc_s3a - base | 3660 / 300 | +0.043 [+0.023, +0.063] (p 0.0001) | -0.028 [-0.047, -0.009] (p 0.0038) | -0.019 [-0.024, -0.014] (p 0.0001) | -0.045 [-0.054, -0.035] (p 0.0001) |
| indomain_circuit - base | 3660 / 300 | -0.120 [-0.138, -0.102] (p 0.0001) | +0.113 [+0.095, +0.133] (p 0.0001) | +0.049 [+0.044, +0.054] (p 0.0001) | +0.123 [+0.113, +0.134] (p 0.0001) |

## Shortcut / leakage diagnostics (plan section 21)

| Model | variant | Top-1 | norm regret | NDCG | pairwise | note |
|---|---|---:|---:|---:|---:|---|
| Base Llama-3.1-8B-Instruct | permuted | 0.317 | 0.473 | 0.800 | 0.482 | same payload chosen as unpermuted: 0.253 |
| Base Llama-3.1-8B-Instruct | no_task_name | 0.331 | 0.465 | 0.799 | 0.482 |  |
| Base Llama-3.1-8B-Instruct | no_history | 0.321 | 0.481 | 0.796 | 0.479 |  |
| Base Llama-3.1-8B-Instruct | anon_payload | 0.367 | 0.421 | 0.811 | 0.500 |  |
| JOINT policy + Soft-EIG ranking (MW_to_C; primary) | permuted | 0.284 | 0.515 | 0.792 | 0.470 | same payload chosen as unpermuted: 0.396 |
| JOINT policy + Soft-EIG ranking (MW_to_C; primary) | no_task_name | 0.296 | 0.499 | 0.795 | 0.476 |  |
| JOINT policy + Soft-EIG ranking (MW_to_C; primary) | no_history | 0.222 | 0.634 | 0.760 | 0.436 |  |
| JOINT policy + Soft-EIG ranking (MW_to_C; primary) | anon_payload | 0.361 | 0.423 | 0.811 | 0.499 |  |

## Interpretation (plan section 27 rules, applied mechanically)

Case D: source ranking learned, held-out transfer null (Soft-EIG does not beat Base) -> the information-value criterion stays task-specific under two-source training; NEGATIVE transfer: Soft-EIG is significantly worse than Base and Shuffled on held-out regret.

Limits (amendment 6): this tests valuation among 8 given legal actions only; the free-form Stage 3a negative (repetition beyond the source horizon, no read-out) stands regardless; one seed per condition; the preliminary bank is rows 0-99 of one held-out task.
