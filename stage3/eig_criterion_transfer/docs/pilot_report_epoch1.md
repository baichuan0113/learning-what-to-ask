# Stage 3b EARLY pilot (epoch-1 checkpoints): MW -> Circuit, rows 0-99

Generated 2026-09-17T16:38:55-0500 from `outputs/eval/circuit_pilot_rows100_epoch1/results.json`.  Metrics on the contrast examples (EIG spread >= 1e-3); Top-1 is tie-aware; normalized EIG regret = (g_max - g_chosen) / (g_max - g_min) is the primary cross-task metric; NDCG@8 on min-max EIG relevance; pairwise = fraction of candidate pairs (|dEIG| > tol) ordered like the EIG.  Paired contrasts: episode-clustered bootstrap (10,000 resamples), 95 % percentile CI, two-sided bootstrap p.

## Table 1 — source validation manipulation check (plan section 20)

| Model | source_movie_val: norm regret ↓ / Top-1 ↑ / NDCG ↑ / max letter share | source_word_val: norm regret ↓ / Top-1 ↑ / NDCG ↑ / max letter share | source_movie_val_teacher: norm regret ↓ / Top-1 ↑ / NDCG ↑ / max letter share | source_word_val_teacher: norm regret ↓ / Top-1 ↑ / NDCG ↑ / max letter share |
|---|---|---|---|---|
| Base Llama-3.1-8B-Instruct | 0.474 / 0.134 / 0.816 / 0.344 | 0.395 / 0.216 / 0.845 / 0.248 | 0.428 / 0.155 / 0.823 / 0.343 | 0.384 / 0.273 / 0.844 / 0.280 |
| Shuffled-EIG (MW -> C) EPOCH 1 | 0.478 / 0.116 / 0.812 / 1.000 | 0.443 / 0.166 / 0.827 / 0.991 | 0.467 / 0.140 / 0.816 / 1.000 | 0.474 / 0.190 / 0.819 / 0.991 |
| Hard-EIG (MW -> C) EPOCH 1 | 0.486 / 0.120 / 0.810 / 1.000 | 0.426 / 0.186 / 0.836 / 1.000 | 0.457 / 0.121 / 0.815 / 1.000 | 0.478 / 0.169 / 0.820 / 1.000 |
| Soft-EIG (MW -> C) EPOCH 1 | 0.468 / 0.117 / 0.812 / 0.969 | 0.423 / 0.190 / 0.833 / 0.977 | 0.467 / 0.122 / 0.817 / 0.984 | 0.442 / 0.173 / 0.829 / 0.977 |
| ELBO-teacher action (MW -> C) EPOCH 1 | 0.465 / 0.122 / 0.817 / 1.000 | 0.323 / 0.274 / 0.855 / 0.535 | 0.453 / 0.139 / 0.817 / 1.000 | 0.374 / 0.195 / 0.844 / 0.547 |

## Table 2 — held-out EIG criterion transfer on `heldout_circuit` (rows < 100)

| Model | n | Top-1 ↑ | norm regret ↓ | NDCG@8 ↑ | pairwise ↑ | raw regret ↓ | EIG-history states: norm regret | random-history states: norm regret | max letter share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base Llama-3.1-8B-Instruct | 1262 | 0.184 | 0.529 | 0.783 | 0.442 | 0.3593 | 0.535 | 0.525 | 0.399 |
| Shuffled-EIG (MW -> C) EPOCH 1 | 1262 | 0.253 | 0.413 | 0.813 | 0.504 | 0.2884 | 0.427 | 0.404 | 1.000 |
| Hard-EIG (MW -> C) EPOCH 1 | 1262 | 0.242 | 0.423 | 0.814 | 0.508 | 0.2914 | 0.452 | 0.403 | 1.000 |
| Soft-EIG (MW -> C) EPOCH 1 | 1262 | 0.235 | 0.424 | 0.809 | 0.491 | 0.3049 | 0.440 | 0.413 | 0.987 |
| ELBO-teacher action (MW -> C) EPOCH 1 | 1262 | 0.180 | 0.515 | 0.785 | 0.429 | 0.3285 | 0.544 | 0.494 | 0.776 |

Chance Top-1 on this bank (mean fraction of tied-optimal candidates): 0.243; low-contrast sets excluded: 338.

## Table 3 — paired contrasts on `heldout_circuit` (B − A)

| B − A | examples / episodes | Δ norm regret ↓ | Δ Top-1 ↑ | Δ NDCG ↑ | Δ pairwise ↑ |
|---|---:|---|---|---|---|
| soft_eig - base | 1262 / 100 | -0.105 [-0.141, -0.068] (p 0.0001) | +0.051 [+0.018, +0.083] (p 0.003) | +0.027 [+0.016, +0.037] (p 0.0001) | +0.049 [+0.032, +0.066] (p 0.0001) |
| soft_eig - shuffled_eig | 1262 / 100 | +0.011 [-0.021, +0.044] (p 0.522) | -0.018 [-0.049, +0.013] (p 0.269) | -0.004 [-0.014, +0.006] (p 0.463) | -0.013 [-0.030, +0.004] (p 0.135) |
| soft_eig - hard_eig | 1262 / 100 | +0.001 [-0.031, +0.034] (p 0.95) | -0.008 [-0.039, +0.023] (p 0.643) | -0.005 [-0.013, +0.003] (p 0.235) | -0.017 [-0.027, -0.006] (p 0.0022) |
| hard_eig - base | 1262 / 100 | -0.106 [-0.140, -0.073] (p 0.0001) | +0.059 [+0.030, +0.088] (p 0.0004) | +0.032 [+0.022, +0.041] (p 0.0001) | +0.066 [+0.050, +0.082] (p 0.0001) |
| shuffled_eig - base | 1262 / 100 | -0.116 [-0.148, -0.083] (p 0.0001) | +0.069 [+0.037, +0.101] (p 0.0001) | +0.031 [+0.022, +0.039] (p 0.0001) | +0.062 [+0.047, +0.077] (p 0.0001) |
| teacher_action - base | 1262 / 100 | -0.014 [-0.049, +0.020] (p 0.402) | -0.004 [-0.030, +0.021] (p 0.791) | +0.002 [-0.007, +0.011] (p 0.636) | -0.012 [-0.028, +0.003] (p 0.116) |
| teacher_action - soft_eig | 1262 / 100 | +0.090 [+0.064, +0.116] (p 0.0001) | -0.055 [-0.083, -0.027] (p 0.0001) | -0.025 [-0.031, -0.019] (p 0.0001) | -0.062 [-0.074, -0.048] (p 0.0001) |

## Interpretation (plan section 27 rules, applied mechanically)

Case E: source-task ranking not learned in-domain -> the held-out result is uninterpretable.

Limits (amendment 6): this tests valuation among 8 given legal actions only; the free-form Stage 3a negative (repetition beyond the source horizon, no read-out) stands regardless; one seed per condition; the preliminary bank is rows 0-99 of one held-out task.
