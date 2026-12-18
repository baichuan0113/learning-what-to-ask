# Stage 3b option 1 pilot (joint policy + ranking): MW -> Circuit, rows 0-99

Generated 2026-09-17T22:19:57-0500 from `outputs/eval/circuit_pilot_rows100_joint/results.json`.  Metrics on the contrast examples (EIG spread >= 1e-3); Top-1 is tie-aware; normalized EIG regret = (g_max - g_chosen) / (g_max - g_min) is the primary cross-task metric; NDCG@8 on min-max EIG relevance; pairwise = fraction of candidate pairs (|dEIG| > tol) ordered like the EIG.  Paired contrasts: episode-clustered bootstrap (10,000 resamples), 95 % percentile CI, two-sided bootstrap p.

## Table 1 — source validation manipulation check (plan section 20)

| Model | source_movie_val: norm regret ↓ / Top-1 ↑ / NDCG ↑ / max letter share | source_word_val: norm regret ↓ / Top-1 ↑ / NDCG ↑ / max letter share | source_movie_val_teacher: norm regret ↓ / Top-1 ↑ / NDCG ↑ / max letter share | source_word_val_teacher: norm regret ↓ / Top-1 ↑ / NDCG ↑ / max letter share |
|---|---|---|---|---|
| Base Llama-3.1-8B-Instruct | 0.474 / 0.134 / 0.816 / 0.344 | 0.395 / 0.216 / 0.845 / 0.248 | 0.428 / 0.155 / 0.823 / 0.343 | 0.384 / 0.273 / 0.844 / 0.280 |
| JOINT policy + Shuffled-EIG ranking (MW -> C; control) | 0.466 / 0.129 / 0.815 / 0.772 | 0.436 / 0.177 / 0.831 / 0.966 | 0.469 / 0.139 / 0.815 / 0.787 | 0.468 / 0.197 / 0.818 / 0.951 |
| JOINT policy + Hard-EIG ranking (MW -> C) | 0.457 / 0.128 / 0.816 / 0.821 | 0.434 / 0.177 / 0.834 / 0.870 | 0.462 / 0.131 / 0.816 / 0.820 | 0.445 / 0.182 / 0.822 / 0.852 |
| JOINT policy + Soft-EIG ranking (MW -> C; primary) | 0.227 / 0.453 / 0.907 / 0.165 | 0.141 / 0.454 / 0.947 / 0.166 | 0.232 / 0.522 / 0.909 / 0.168 | 0.204 / 0.333 / 0.939 / 0.144 |
| Track C S3A-c student (policy only, no ranking loss) | 0.449 / 0.174 / 0.821 / 0.339 | 0.377 / 0.210 / 0.850 / 0.215 | 0.436 / 0.177 / 0.826 / 0.338 | 0.402 / 0.225 / 0.843 / 0.234 |
| Stage-2 in-domain circuit ELBO+EIG student (ceiling reference) | 0.457 / 0.133 / 0.818 / 0.448 | 0.397 / 0.192 / 0.841 / 0.505 | 0.468 / 0.136 / 0.815 / 0.450 | 0.430 / 0.219 / 0.834 / 0.529 |

## Table 2 — held-out EIG criterion transfer on `heldout_circuit` (rows < 100)

| Model | n | Top-1 ↑ | norm regret ↓ | NDCG@8 ↑ | pairwise ↑ | raw regret ↓ | EIG-history states: norm regret | random-history states: norm regret | max letter share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base Llama-3.1-8B-Instruct | 1262 | 0.184 | 0.529 | 0.783 | 0.442 | 0.3593 | 0.535 | 0.525 | 0.399 |
| JOINT policy + Shuffled-EIG ranking (MW -> C; control) | 1262 | 0.250 | 0.414 | 0.815 | 0.506 | 0.2915 | 0.423 | 0.408 | 0.917 |
| JOINT policy + Hard-EIG ranking (MW -> C) | 1262 | 0.235 | 0.433 | 0.811 | 0.502 | 0.2983 | 0.446 | 0.423 | 0.869 |
| JOINT policy + Soft-EIG ranking (MW -> C; primary) | 1262 | 0.132 | 0.619 | 0.750 | 0.324 | 0.3641 | 0.733 | 0.539 | 0.398 |
| Track C S3A-c student (policy only, no ranking loss) | 1262 | 0.191 | 0.528 | 0.772 | 0.403 | 0.3606 | 0.547 | 0.514 | 0.425 |
| Stage-2 in-domain circuit ELBO+EIG student (ceiling reference) | 1262 | 0.301 | 0.449 | 0.812 | 0.508 | 0.2967 | 0.508 | 0.408 | 0.539 |

Chance Top-1 on this bank (mean fraction of tied-optimal candidates): 0.243; low-contrast sets excluded: 338.

## Table 3 — paired contrasts on `heldout_circuit` (B − A)

| B − A | examples / episodes | Δ norm regret ↓ | Δ Top-1 ↑ | Δ NDCG ↑ | Δ pairwise ↑ |
|---|---:|---|---|---|---|
| joint_soft - base | 1262 / 100 | +0.090 [+0.060, +0.119] (p 0.0001) | -0.052 [-0.074, -0.029] (p 0.0001) | -0.033 [-0.040, -0.025] (p 0.0001) | -0.118 [-0.131, -0.104] (p 0.0001) |
| joint_soft - joint_shuffled | 1262 / 100 | +0.205 [+0.177, +0.232] (p 0.0001) | -0.118 [-0.148, -0.087] (p 0.0001) | -0.065 [-0.073, -0.057] (p 0.0001) | -0.182 [-0.198, -0.166] (p 0.0001) |
| joint_soft - joint_hard | 1262 / 100 | +0.186 [+0.156, +0.216] (p 0.0001) | -0.103 [-0.129, -0.078] (p 0.0001) | -0.061 [-0.069, -0.052] (p 0.0001) | -0.179 [-0.193, -0.164] (p 0.0001) |
| joint_hard - base | 1262 / 100 | -0.096 [-0.133, -0.061] (p 0.0001) | +0.052 [+0.025, +0.079] (p 0.0004) | +0.028 [+0.018, +0.038] (p 0.0001) | +0.060 [+0.043, +0.078] (p 0.0001) |
| joint_shuffled - base | 1262 / 100 | -0.115 [-0.147, -0.083] (p 0.0001) | +0.067 [+0.033, +0.099] (p 0.0001) | +0.032 [+0.023, +0.041] (p 0.0001) | +0.064 [+0.048, +0.079] (p 0.0001) |
| joint_soft - trackc_s3a | 1262 / 100 | +0.091 [+0.062, +0.120] (p 0.0001) | -0.059 [-0.084, -0.033] (p 0.0001) | -0.022 [-0.029, -0.015] (p 0.0001) | -0.079 [-0.092, -0.066] (p 0.0001) |
| joint_shuffled - trackc_s3a | 1262 / 100 | -0.113 [-0.143, -0.083] (p 0.0001) | +0.059 [+0.024, +0.094] (p 0.0018) | +0.043 [+0.035, +0.050] (p 0.0001) | +0.103 [+0.091, +0.116] (p 0.0001) |
| trackc_s3a - base | 1262 / 100 | -0.001 [-0.031, +0.029] (p 0.911) | +0.007 [-0.019, +0.035] (p 0.623) | -0.011 [-0.019, -0.003] (p 0.0074) | -0.039 [-0.053, -0.026] (p 0.0001) |
| indomain_circuit - base | 1262 / 100 | -0.080 [-0.112, -0.048] (p 0.0001) | +0.117 [+0.086, +0.148] (p 0.0001) | +0.029 [+0.020, +0.038] (p 0.0001) | +0.066 [+0.051, +0.081] (p 0.0001) |

## Shortcut / leakage diagnostics (plan section 21)

| Model | variant | Top-1 | norm regret | NDCG | pairwise | note |
|---|---|---:|---:|---:|---:|---|
| Base Llama-3.1-8B-Instruct | permuted | 0.174 | 0.528 | 0.784 | 0.442 | same payload chosen as unpermuted: 0.236 |
| Base Llama-3.1-8B-Instruct | no_task_name | 0.197 | 0.518 | 0.786 | 0.454 |  |
| Base Llama-3.1-8B-Instruct | no_history | 0.170 | 0.535 | 0.780 | 0.435 |  |
| Base Llama-3.1-8B-Instruct | anon_payload | 0.264 | 0.405 | 0.816 | 0.510 |  |
| JOINT policy + Soft-EIG ranking (MW -> C; primary) | permuted | 0.137 | 0.614 | 0.752 | 0.324 | same payload chosen as unpermuted: 0.433 |
| JOINT policy + Soft-EIG ranking (MW -> C; primary) | no_task_name | 0.134 | 0.607 | 0.752 | 0.327 |  |
| JOINT policy + Soft-EIG ranking (MW -> C; primary) | no_history | 0.082 | 0.746 | 0.710 | 0.258 |  |
| JOINT policy + Soft-EIG ranking (MW -> C; primary) | anon_payload | 0.242 | 0.428 | 0.813 | 0.502 |  |

## Interpretation (plan section 27 rules, applied mechanically)

Case D: source ranking learned, held-out transfer null (Soft-EIG does not beat Base) -> the information-value criterion stays task-specific under two-source training; NEGATIVE transfer: Soft-EIG is significantly worse than Base and Shuffled on held-out regret.

Limits (amendment 6): this tests valuation among 8 given legal actions only; the free-form Stage 3a negative (repetition beyond the source horizon, no read-out) stands regardless; one seed per condition; the preliminary bank is rows 0-99 of one held-out task.
