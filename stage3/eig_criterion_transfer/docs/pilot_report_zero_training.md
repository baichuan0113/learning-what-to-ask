# Stage 3b pilot: zero-training conditions on circuit rows 0-99

Generated 2026-09-17T14:40:57-0500 from `outputs/eval/circuit_pilot_rows100/results.json`.  Metrics on the contrast examples (EIG spread >= 1e-3); Top-1 is tie-aware; normalized EIG regret = (g_max - g_chosen) / (g_max - g_min) is the primary cross-task metric; NDCG@8 on min-max EIG relevance; pairwise = fraction of candidate pairs (|dEIG| > tol) ordered like the EIG.  Paired contrasts: episode-clustered bootstrap (10,000 resamples), 95 % percentile CI, two-sided bootstrap p.

## Table 1 — source validation manipulation check (plan section 20)

| Model | source_movie_val: norm regret ↓ / Top-1 ↑ / NDCG ↑ / max letter share | source_word_val: norm regret ↓ / Top-1 ↑ / NDCG ↑ / max letter share | source_movie_val_teacher: norm regret ↓ / Top-1 ↑ / NDCG ↑ / max letter share | source_word_val_teacher: norm regret ↓ / Top-1 ↑ / NDCG ↑ / max letter share |
|---|---|---|---|---|
| Base Llama-3.1-8B-Instruct | 0.474 / 0.134 / 0.816 / 0.344 | 0.395 / 0.216 / 0.845 / 0.248 | 0.428 / 0.155 / 0.823 / 0.343 | 0.384 / 0.273 / 0.844 / 0.280 |
| Shuffled-EIG (MW -> C; same compute, permuted targets) | – | – | – | – |
| Hard-EIG (MW -> C) | – | – | – | – |
| Soft-EIG (MW -> C; primary) | – | – | – | – |
| ELBO-teacher action (MW -> C; bridge to Stage 2) | – | – | – | – |
| Track C S3A-c student (no ranking training) | 0.449 / 0.174 / 0.821 / 0.339 | 0.377 / 0.210 / 0.850 / 0.215 | 0.436 / 0.177 / 0.826 / 0.338 | 0.402 / 0.225 / 0.843 / 0.234 |
| Track N S3A student (no ranking training) | 0.470 / 0.128 / 0.816 / 0.436 | 0.427 / 0.199 / 0.834 / 0.547 | 0.450 / 0.147 / 0.822 / 0.414 | 0.445 / 0.203 / 0.825 / 0.562 |
| Stage-2 in-domain circuit ELBO+EIG student (ceiling reference) | 0.457 / 0.133 / 0.818 / 0.448 | 0.397 / 0.192 / 0.841 / 0.505 | 0.468 / 0.136 / 0.815 / 0.450 | 0.430 / 0.219 / 0.834 / 0.529 |

## Table 2 — held-out EIG criterion transfer on `heldout_circuit` (rows < 100)

| Model | n | Top-1 ↑ | norm regret ↓ | NDCG@8 ↑ | pairwise ↑ | raw regret ↓ | EIG-history states: norm regret | random-history states: norm regret | max letter share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base Llama-3.1-8B-Instruct | 1262 | 0.184 | 0.529 | 0.783 | 0.413 | 0.3593 | 0.535 | 0.525 | 0.399 |
| Track C S3A-c student (no ranking training) | 1262 | 0.191 | 0.528 | 0.772 | 0.391 | 0.3606 | 0.547 | 0.514 | 0.425 |
| Track N S3A student (no ranking training) | 1262 | 0.193 | 0.508 | 0.790 | 0.449 | 0.3386 | 0.539 | 0.486 | 0.599 |
| Stage-2 in-domain circuit ELBO+EIG student (ceiling reference) | 1262 | 0.301 | 0.449 | 0.812 | 0.475 | 0.2967 | 0.508 | 0.408 | 0.539 |

Chance Top-1 on this bank (mean fraction of tied-optimal candidates): 0.243; low-contrast sets excluded: 338.

## Table 3 — paired contrasts on `heldout_circuit` (B − A)

| B − A | examples / episodes | Δ norm regret ↓ | Δ Top-1 ↑ | Δ NDCG ↑ | Δ pairwise ↑ |
|---|---:|---|---|---|---|
| trackc_s3a - base | 1262 / 100 | -0.001 [-0.031, +0.029] (p 0.911) | +0.007 [-0.019, +0.035] (p 0.623) | -0.011 [-0.019, -0.003] (p 0.0074) | -0.022 [-0.035, -0.009] (p 0.0014) |
| trackn_s3a - base | 1262 / 100 | -0.021 [-0.055, +0.013] (p 0.23) | +0.009 [-0.019, +0.036] (p 0.546) | +0.007 [-0.002, +0.016] (p 0.122) | +0.036 [+0.020, +0.053] (p 0.0001) |
| indomain_circuit - base | 1262 / 100 | -0.080 [-0.112, -0.048] (p 0.0001) | +0.117 [+0.086, +0.148] (p 0.0001) | +0.029 [+0.020, +0.038] (p 0.0001) | +0.062 [+0.046, +0.078] (p 0.0001) |

## Shortcut / leakage diagnostics (plan section 21)

| Model | variant | Top-1 | norm regret | NDCG | pairwise | note |
|---|---|---:|---:|---:|---:|---|
| Base Llama-3.1-8B-Instruct | permuted | 0.174 | 0.528 | 0.784 | 0.411 | same payload chosen as unpermuted: 0.236 |
| Base Llama-3.1-8B-Instruct | no_task_name | 0.197 | 0.518 | 0.786 | 0.426 |  |
| Base Llama-3.1-8B-Instruct | no_history | 0.170 | 0.535 | 0.780 | 0.405 |  |
| Base Llama-3.1-8B-Instruct | anon_payload | 0.264 | 0.405 | 0.816 | 0.484 |  |

## Interpretation (plan section 27 rules, applied mechanically)

Case no Soft-EIG result yet.

Limits (amendment 6): this tests valuation among 8 given legal actions only; the free-form Stage 3a negative (repetition beyond the source horizon, no read-out) stands regardless; one seed per condition; the preliminary bank is rows 0-99 of one held-out task.
