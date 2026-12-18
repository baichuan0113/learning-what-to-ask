# Stage 3b option 1: CW -> Movie held-out (1,000 rows) + source checks

Generated 2026-09-18T00:52:44-0500 from `outputs/eval/movie_joint_rows1000/results.json`.  Metrics on the contrast examples (EIG spread >= 1e-3); Top-1 is tie-aware; normalized EIG regret = (g_max - g_chosen) / (g_max - g_min) is the primary cross-task metric; NDCG@8 on min-max EIG relevance; pairwise = fraction of candidate pairs (|dEIG| > tol) ordered like the EIG.  Paired contrasts: episode-clustered bootstrap (10,000 resamples), 95 % percentile CI, two-sided bootstrap p.

## Table 1 — source validation manipulation check (plan section 20)

| Model | source_circuit_val: norm regret ↓ / Top-1 ↑ / NDCG ↑ / max letter share | source_word_val: norm regret ↓ / Top-1 ↑ / NDCG ↑ / max letter share |
|---|---|---|
| Base Llama-3.1-8B-Instruct | 0.429 / 0.399 / 0.844 / 0.413 | 0.395 / 0.216 / 0.845 / 0.248 |
| JOINT policy + Shuffled-EIG ranking (CW_to_M; control) | 0.313 / 0.488 / 0.870 / 0.784 | 0.410 / 0.218 / 0.835 / 0.776 |
| JOINT policy + Soft-EIG ranking (CW_to_M; primary) | 0.001 / 0.934 / 1.000 / 0.306 | 0.144 / 0.473 / 0.949 / 0.177 |
| Track C S3C-c student (policy only) | 0.341 / 0.502 / 0.870 / 0.599 | 0.374 / 0.199 / 0.854 / 0.500 |
| Stage-2 in-domain movie ELBO+EIG v2 student (ceiling reference) | 0.499 / 0.349 / 0.833 / 0.301 | 0.415 / 0.222 / 0.838 / 0.933 |

## Table 2 — held-out EIG criterion transfer on `heldout_movie` (rows < 1000)

| Model | n | Top-1 ↑ | norm regret ↓ | NDCG@8 ↑ | pairwise ↑ | raw regret ↓ | EIG-history states: norm regret | random-history states: norm regret | max letter share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base Llama-3.1-8B-Instruct | 16000 | 0.115 | 0.457 | 0.822 | 0.496 | 0.1461 | 0.469 | 0.445 | 0.260 |
| JOINT policy + Shuffled-EIG ranking (CW_to_M; control) | 16000 | 0.123 | 0.448 | 0.824 | 0.500 | 0.1422 | 0.459 | 0.436 | 0.893 |
| JOINT policy + Soft-EIG ranking (CW_to_M; primary) | 16000 | 0.112 | 0.458 | 0.822 | 0.499 | 0.1458 | 0.472 | 0.445 | 0.213 |
| Track C S3C-c student (policy only) | 16000 | 0.123 | 0.445 | 0.825 | 0.503 | 0.1413 | 0.463 | 0.426 | 0.541 |
| Stage-2 in-domain movie ELBO+EIG v2 student (ceiling reference) | 16000 | 0.130 | 0.437 | 0.828 | 0.506 | 0.1392 | 0.448 | 0.426 | 0.924 |

Chance Top-1 on this bank (mean fraction of tied-optimal candidates): 0.125; low-contrast sets excluded: 0.

## Table 3 — paired contrasts on `heldout_movie` (B − A)

| B − A | examples / episodes | Δ norm regret ↓ | Δ Top-1 ↑ | Δ NDCG ↑ | Δ pairwise ↑ |
|---|---:|---|---|---|---|
| joint_soft - base | 16000 / 1000 | +0.002 [-0.005, +0.009] (p 0.668) | -0.003 [-0.010, +0.004] (p 0.372) | +0.001 [-0.001, +0.003] (p 0.462) | +0.003 [+0.000, +0.007] (p 0.045) |
| joint_soft - joint_shuffled | 16000 / 1000 | +0.011 [+0.003, +0.018] (p 0.0032) | -0.010 [-0.017, -0.004] (p 0.0028) | -0.002 [-0.004, -0.000] (p 0.0236) | -0.001 [-0.004, +0.002] (p 0.554) |
| joint_shuffled - base | 16000 / 1000 | -0.009 [-0.016, -0.002] (p 0.0158) | +0.007 [+0.000, +0.014] (p 0.04) | +0.003 [+0.001, +0.005] (p 0.0024) | +0.004 [+0.001, +0.007] (p 0.0052) |
| joint_soft - trackc_s3c | 16000 / 1000 | +0.014 [+0.007, +0.021] (p 0.0001) | -0.011 [-0.018, -0.004] (p 0.001) | -0.003 [-0.005, -0.001] (p 0.0018) | -0.003 [-0.007, -0.000] (p 0.0328) |
| trackc_s3c - base | 16000 / 1000 | -0.012 [-0.019, -0.006] (p 0.0001) | +0.008 [+0.002, +0.015] (p 0.0088) | +0.004 [+0.002, +0.005] (p 0.0001) | +0.007 [+0.004, +0.009] (p 0.0001) |
| indomain_movie - base | 16000 / 1000 | -0.020 [-0.027, -0.013] (p 0.0001) | +0.015 [+0.008, +0.022] (p 0.0001) | +0.006 [+0.004, +0.008] (p 0.0001) | +0.010 [+0.007, +0.013] (p 0.0001) |

## Shortcut / leakage diagnostics (plan section 21)

| Model | variant | Top-1 | norm regret | NDCG | pairwise | note |
|---|---|---:|---:|---:|---:|---|
| Base Llama-3.1-8B-Instruct | permuted | 0.121 | 0.448 | 0.823 | 0.498 | same payload chosen as unpermuted: 0.318 |
| Base Llama-3.1-8B-Instruct | no_task_name | 0.119 | 0.453 | 0.822 | 0.497 |  |
| Base Llama-3.1-8B-Instruct | no_history | 0.126 | 0.440 | 0.826 | 0.503 |  |
| Base Llama-3.1-8B-Instruct | anon_payload | 0.123 | 0.446 | 0.825 | 0.501 |  |
| JOINT policy + Soft-EIG ranking (CW_to_M; primary) | permuted | 0.112 | 0.456 | 0.823 | 0.500 | same payload chosen as unpermuted: 0.628 |
| JOINT policy + Soft-EIG ranking (CW_to_M; primary) | no_task_name | 0.110 | 0.459 | 0.822 | 0.499 |  |
| JOINT policy + Soft-EIG ranking (CW_to_M; primary) | no_history | 0.114 | 0.446 | 0.825 | 0.500 |  |
| JOINT policy + Soft-EIG ranking (CW_to_M; primary) | anon_payload | 0.120 | 0.449 | 0.824 | 0.500 |  |

## Interpretation (plan section 27 rules, applied mechanically)

Case D: source ranking learned, held-out transfer null (Soft-EIG does not beat Base) -> the information-value criterion stays task-specific under two-source training; NEGATIVE transfer: Soft-EIG is significantly worse than Shuffled on held-out regret.

Limits (amendment 6): this tests valuation among 8 given legal actions only; the free-form Stage 3a negative (repetition beyond the source horizon, no read-out) stands regardless; one seed per condition; the preliminary bank is rows 0-99 of one held-out task.
