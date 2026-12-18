# Stage 3b option 1: MC -> Word held-out (400 rows) + source checks

Generated 2026-09-18T10:31:02-0500 from `outputs/eval/word_joint_rows400/results.json`.  Metrics on the contrast examples (EIG spread >= 1e-3); Top-1 is tie-aware; normalized EIG regret = (g_max - g_chosen) / (g_max - g_min) is the primary cross-task metric; NDCG@8 on min-max EIG relevance; pairwise = fraction of candidate pairs (|dEIG| > tol) ordered like the EIG.  Paired contrasts: episode-clustered bootstrap (10,000 resamples), 95 % percentile CI, two-sided bootstrap p.

## Table 1 — source validation manipulation check (plan section 20)

| Model | source_movie_val: norm regret ↓ / Top-1 ↑ / NDCG ↑ / max letter share | source_circuit_val: norm regret ↓ / Top-1 ↑ / NDCG ↑ / max letter share |
|---|---|---|
| Base Llama-3.1-8B-Instruct | 0.474 / 0.134 / 0.816 / 0.344 | 0.429 / 0.399 / 0.844 / 0.413 |
| JOINT policy + Shuffled-EIG ranking (MC_to_W; control) | 0.473 / 0.122 / 0.811 / 0.647 | 0.272 / 0.531 / 0.875 / 0.560 |
| JOINT policy + Soft-EIG ranking (MC_to_W; primary) | 0.235 / 0.453 / 0.903 / 0.146 | 0.003 / 0.856 / 0.999 / 0.305 |
| Track C S3B-c student (policy only) | 0.454 / 0.134 / 0.822 / 0.606 | 0.373 / 0.460 / 0.855 / 0.680 |
| Stage-2 in-domain word ELBO+EIG v2 student (ceiling reference) | 0.448 / 0.126 / 0.821 / 0.919 | 0.309 / 0.481 / 0.873 / 0.495 |

## Table 2 — held-out EIG criterion transfer on `heldout_word` (rows < 400)

| Model | n | Top-1 ↑ | norm regret ↓ | NDCG@8 ↑ | pairwise ↑ | raw regret ↓ | EIG-history states: norm regret | random-history states: norm regret | max letter share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base Llama-3.1-8B-Instruct | 1746 | 0.191 | 0.385 | 0.848 | 0.531 | 0.3306 | 0.384 | 0.387 | 0.316 |
| JOINT policy + Shuffled-EIG ranking (MC_to_W; control) | 1746 | 0.160 | 0.450 | 0.826 | 0.494 | 0.3905 | 0.441 | 0.459 | 0.528 |
| JOINT policy + Soft-EIG ranking (MC_to_W; primary) | 1746 | 0.177 | 0.400 | 0.839 | 0.504 | 0.3414 | 0.397 | 0.402 | 0.219 |
| Track C S3B-c student (policy only) | 1746 | 0.192 | 0.398 | 0.844 | 0.523 | 0.3403 | 0.392 | 0.404 | 0.325 |
| Stage-2 in-domain word ELBO+EIG v2 student (ceiling reference) | 1746 | 0.175 | 0.421 | 0.838 | 0.517 | 0.3688 | 0.424 | 0.418 | 0.467 |

Chance Top-1 on this bank (mean fraction of tied-optimal candidates): 0.160; low-contrast sets excluded: 4392.

## Table 3 — paired contrasts on `heldout_word` (B − A)

| B − A | examples / episodes | Δ norm regret ↓ | Δ Top-1 ↑ | Δ NDCG ↑ | Δ pairwise ↑ |
|---|---:|---|---|---|---|
| joint_soft - base | 1746 / 400 | +0.014 [-0.005, +0.033] (p 0.129) | -0.014 [-0.036, +0.007] (p 0.195) | -0.009 [-0.014, -0.004] (p 0.0002) | -0.026 [-0.036, -0.016] (p 0.0001) |
| joint_soft - joint_shuffled | 1746 / 400 | -0.050 [-0.072, -0.029] (p 0.0001) | +0.017 [-0.007, +0.042] (p 0.184) | +0.013 [+0.008, +0.019] (p 0.0001) | +0.011 [+0.002, +0.019] (p 0.0178) |
| joint_shuffled - base | 1746 / 400 | +0.065 [+0.045, +0.085] (p 0.0001) | -0.032 [-0.054, -0.009] (p 0.0078) | -0.022 [-0.028, -0.017] (p 0.0001) | -0.037 [-0.046, -0.028] (p 0.0001) |
| joint_soft - trackc_s3b | 1746 / 400 | +0.002 [-0.019, +0.021] (p 0.877) | -0.015 [-0.038, +0.007] (p 0.193) | -0.005 [-0.010, +0.000] (p 0.0766) | -0.018 [-0.028, -0.008] (p 0.0004) |
| trackc_s3b - base | 1746 / 400 | +0.013 [-0.005, +0.030] (p 0.147) | +0.001 [-0.019, +0.022] (p 0.952) | -0.004 [-0.008, -0.000] (p 0.0492) | -0.008 [-0.015, -0.001] (p 0.0204) |
| indomain_word - base | 1746 / 400 | +0.036 [+0.015, +0.057] (p 0.0016) | -0.016 [-0.039, +0.007] (p 0.176) | -0.010 [-0.016, -0.005] (p 0.0002) | -0.014 [-0.022, -0.005] (p 0.0016) |

## Shortcut / leakage diagnostics (plan section 21)

| Model | variant | Top-1 | norm regret | NDCG | pairwise | note |
|---|---|---:|---:|---:|---:|---|
| Base Llama-3.1-8B-Instruct | permuted | 0.187 | 0.374 | 0.850 | 0.529 | same payload chosen as unpermuted: 0.294 |
| Base Llama-3.1-8B-Instruct | no_task_name | 0.201 | 0.382 | 0.848 | 0.531 |  |
| Base Llama-3.1-8B-Instruct | no_history | 0.191 | 0.385 | 0.848 | 0.529 |  |
| Base Llama-3.1-8B-Instruct | anon_payload | 0.162 | 0.448 | 0.830 | 0.504 |  |
| JOINT policy + Soft-EIG ranking (MC_to_W; primary) | permuted | 0.181 | 0.398 | 0.841 | 0.509 | same payload chosen as unpermuted: 0.545 |
| JOINT policy + Soft-EIG ranking (MC_to_W; primary) | no_task_name | 0.183 | 0.390 | 0.844 | 0.512 |  |
| JOINT policy + Soft-EIG ranking (MC_to_W; primary) | no_history | 0.176 | 0.400 | 0.840 | 0.505 |  |
| JOINT policy + Soft-EIG ranking (MC_to_W; primary) | anon_payload | 0.143 | 0.461 | 0.823 | 0.490 |  |

## Interpretation (plan section 27 rules, applied mechanically)

Case D: source ranking learned, held-out transfer null (Soft-EIG does not beat Base) -> the information-value criterion stays task-specific under two-source training.

Limits (amendment 6): this tests valuation among 8 given legal actions only; the free-form Stage 3a negative (repetition beyond the source horizon, no read-out) stands regardless; one seed per condition; the preliminary bank is rows 0-99 of one held-out task.
