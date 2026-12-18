# Stage 3b report: stage3b_circuit_pilot_rows100

Generated 2026-09-17T20:21:19-0500 from `outputs/eval/circuit_pilot_rows100/results.json`.  Metrics on the contrast examples (EIG spread >= 1e-3); Top-1 is tie-aware; normalized EIG regret = (g_max - g_chosen) / (g_max - g_min) is the primary cross-task metric; NDCG@8 on min-max EIG relevance; pairwise = fraction of candidate pairs (|dEIG| > tol) ordered like the EIG.  Paired contrasts: episode-clustered bootstrap (10,000 resamples), 95 % percentile CI, two-sided bootstrap p.

## Table 1 — source validation manipulation check (plan section 20)

| Model | source_movie_val: norm regret ↓ / Top-1 ↑ / NDCG ↑ / max letter share | source_word_val: norm regret ↓ / Top-1 ↑ / NDCG ↑ / max letter share | source_movie_val_teacher: norm regret ↓ / Top-1 ↑ / NDCG ↑ / max letter share | source_word_val_teacher: norm regret ↓ / Top-1 ↑ / NDCG ↑ / max letter share |
|---|---|---|---|---|
| Base Llama-3.1-8B-Instruct | 0.474 / 0.134 / 0.816 / 0.344 | 0.395 / 0.216 / 0.845 / 0.248 | 0.428 / 0.155 / 0.823 / 0.343 | 0.384 / 0.273 / 0.844 / 0.280 |
| Shuffled-EIG (MW -> C; same compute, permuted targets) | 0.480 / 0.121 / 0.812 / 0.414 | 0.427 / 0.188 / 0.835 / 0.485 | 0.452 / 0.133 / 0.820 / 0.389 | 0.480 / 0.197 / 0.813 / 0.510 |
| Hard-EIG (MW -> C) | 0.475 / 0.131 / 0.813 / 0.594 | 0.422 / 0.181 / 0.834 / 0.558 | 0.465 / 0.129 / 0.816 / 0.610 | 0.474 / 0.167 / 0.819 / 0.551 |
| Soft-EIG (MW -> C; primary) | 0.464 / 0.120 / 0.814 / 0.686 | 0.343 / 0.259 / 0.854 / 0.308 | 0.478 / 0.124 / 0.810 / 0.656 | 0.388 / 0.221 / 0.845 / 0.297 |
| ELBO-teacher action (MW -> C; bridge to Stage 2) | 0.465 / 0.122 / 0.817 / 1.000 | 0.323 / 0.274 / 0.855 / 0.535 | 0.453 / 0.139 / 0.817 / 1.000 | 0.374 / 0.195 / 0.844 / 0.547 |
| Track C S3A-c student (no ranking training) | 0.449 / 0.174 / 0.821 / 0.339 | 0.377 / 0.210 / 0.850 / 0.215 | 0.436 / 0.177 / 0.826 / 0.338 | 0.402 / 0.225 / 0.843 / 0.234 |
| Track N S3A student (no ranking training) | 0.470 / 0.128 / 0.816 / 0.436 | 0.427 / 0.199 / 0.834 / 0.547 | 0.450 / 0.147 / 0.822 / 0.414 | 0.445 / 0.203 / 0.825 / 0.562 |
| Stage-2 in-domain circuit ELBO+EIG student (ceiling reference) | 0.457 / 0.133 / 0.818 / 0.448 | 0.397 / 0.192 / 0.841 / 0.505 | 0.468 / 0.136 / 0.815 / 0.450 | 0.430 / 0.219 / 0.834 / 0.529 |

## Table 2 — held-out EIG criterion transfer on `heldout_circuit` (rows < 100)

| Model | n | Top-1 ↑ | norm regret ↓ | NDCG@8 ↑ | pairwise ↑ | raw regret ↓ | EIG-history states: norm regret | random-history states: norm regret | max letter share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base Llama-3.1-8B-Instruct | 1262 | 0.184 | 0.529 | 0.783 | 0.442 | 0.3593 | 0.535 | 0.525 | 0.399 |
| Shuffled-EIG (MW -> C; same compute, permuted targets) | 1262 | 0.229 | 0.452 | 0.808 | 0.499 | 0.3146 | 0.463 | 0.444 | 0.333 |
| Hard-EIG (MW -> C) | 1262 | 0.237 | 0.427 | 0.811 | 0.499 | 0.2916 | 0.450 | 0.410 | 0.679 |
| Soft-EIG (MW -> C; primary) | 1262 | 0.243 | 0.419 | 0.814 | 0.498 | 0.2915 | 0.446 | 0.400 | 0.450 |
| ELBO-teacher action (MW -> C; bridge to Stage 2) | 1262 | 0.180 | 0.515 | 0.785 | 0.429 | 0.3285 | 0.544 | 0.494 | 0.776 |
| Track C S3A-c student (no ranking training) | 1262 | 0.191 | 0.528 | 0.772 | 0.403 | 0.3606 | 0.547 | 0.514 | 0.425 |
| Track N S3A student (no ranking training) | 1262 | 0.193 | 0.508 | 0.790 | 0.456 | 0.3386 | 0.539 | 0.486 | 0.599 |
| Stage-2 in-domain circuit ELBO+EIG student (ceiling reference) | 1262 | 0.301 | 0.449 | 0.812 | 0.508 | 0.2967 | 0.508 | 0.408 | 0.539 |

Chance Top-1 on this bank (mean fraction of tied-optimal candidates): 0.243; low-contrast sets excluded: 338.

## Table 3 — paired contrasts on `heldout_circuit` (B − A)

| B − A | examples / episodes | Δ norm regret ↓ | Δ Top-1 ↑ | Δ NDCG ↑ | Δ pairwise ↑ |
|---|---:|---|---|---|---|
| soft_eig - base | 1262 / 100 | -0.110 [-0.144, -0.076] (p 0.0001) | +0.059 [+0.028, +0.092] (p 0.0002) | +0.032 [+0.023, +0.041] (p 0.0001) | +0.057 [+0.042, +0.071] (p 0.0001) |
| soft_eig - shuffled_eig | 1262 / 100 | -0.033 [-0.059, -0.007] (p 0.0152) | +0.014 [-0.013, +0.042] (p 0.312) | +0.007 [-0.000, +0.014] (p 0.0588) | -0.000 [-0.011, +0.010] (p 0.939) |
| soft_eig - hard_eig | 1262 / 100 | -0.008 [-0.041, +0.025] (p 0.648) | +0.006 [-0.031, +0.045] (p 0.762) | +0.004 [-0.006, +0.013] (p 0.46) | -0.000 [-0.013, +0.013] (p 0.974) |
| hard_eig - base | 1262 / 100 | -0.102 [-0.137, -0.067] (p 0.0001) | +0.053 [+0.024, +0.083] (p 0.0002) | +0.028 [+0.018, +0.038] (p 0.0001) | +0.057 [+0.041, +0.073] (p 0.0001) |
| shuffled_eig - base | 1262 / 100 | -0.077 [-0.112, -0.041] (p 0.0001) | +0.045 [+0.015, +0.075] (p 0.004) | +0.025 [+0.015, +0.035] (p 0.0001) | +0.057 [+0.043, +0.071] (p 0.0001) |
| teacher_action - base | 1262 / 100 | -0.014 [-0.049, +0.020] (p 0.402) | -0.004 [-0.030, +0.021] (p 0.791) | +0.002 [-0.007, +0.011] (p 0.636) | -0.012 [-0.028, +0.003] (p 0.116) |
| teacher_action - soft_eig | 1262 / 100 | +0.095 [+0.066, +0.125] (p 0.0001) | -0.063 [-0.096, -0.032] (p 0.0002) | -0.030 [-0.039, -0.020] (p 0.0001) | -0.069 [-0.084, -0.054] (p 0.0001) |
| trackc_s3a - base | 1262 / 100 | -0.001 [-0.031, +0.029] (p 0.911) | +0.007 [-0.019, +0.035] (p 0.623) | -0.011 [-0.019, -0.003] (p 0.0074) | -0.039 [-0.053, -0.026] (p 0.0001) |
| trackn_s3a - base | 1262 / 100 | -0.021 [-0.055, +0.013] (p 0.23) | +0.009 [-0.019, +0.036] (p 0.546) | +0.007 [-0.002, +0.016] (p 0.122) | +0.014 [-0.002, +0.031] (p 0.08) |
| indomain_circuit - base | 1262 / 100 | -0.080 [-0.112, -0.048] (p 0.0001) | +0.117 [+0.086, +0.148] (p 0.0001) | +0.029 [+0.020, +0.038] (p 0.0001) | +0.066 [+0.051, +0.081] (p 0.0001) |

## Shortcut / leakage diagnostics (plan section 21)

| Model | variant | Top-1 | norm regret | NDCG | pairwise | note |
|---|---|---:|---:|---:|---:|---|
| Base Llama-3.1-8B-Instruct | permuted | 0.174 | 0.528 | 0.784 | 0.442 | same payload chosen as unpermuted: 0.236 |
| Base Llama-3.1-8B-Instruct | no_task_name | 0.197 | 0.518 | 0.786 | 0.454 |  |
| Base Llama-3.1-8B-Instruct | no_history | 0.170 | 0.535 | 0.780 | 0.435 |  |
| Base Llama-3.1-8B-Instruct | anon_payload | 0.264 | 0.405 | 0.816 | 0.510 |  |
| Soft-EIG (MW -> C; primary) | permuted | 0.242 | 0.430 | 0.812 | 0.494 | same payload chosen as unpermuted: 0.139 |
| Soft-EIG (MW -> C; primary) | no_task_name | 0.240 | 0.427 | 0.814 | 0.501 |  |
| Soft-EIG (MW -> C; primary) | no_history | 0.231 | 0.440 | 0.807 | 0.495 |  |
| Soft-EIG (MW -> C; primary) | anon_payload | 0.250 | 0.417 | 0.814 | 0.499 |  |

## Interpretation (plan section 27 rules, applied mechanically)

Case E: source-task ranking not learned in-domain -> the held-out result is uninterpretable.

Limits (amendment 6): this tests valuation among 8 given legal actions only; the free-form Stage 3a negative (repetition beyond the source horizon, no read-out) stands regardless; one seed per condition; the preliminary bank is rows 0-99 of one held-out task.
