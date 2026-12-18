# Stage 3b option 1 EARLY pilot (joint, epoch-1 checkpoints): MW -> Circuit, rows 0-99

Generated 2026-09-17T19:28:09-0500 from `outputs/eval/circuit_pilot_rows100_joint_epoch1/results.json`.  Metrics on the contrast examples (EIG spread >= 1e-3); Top-1 is tie-aware; normalized EIG regret = (g_max - g_chosen) / (g_max - g_min) is the primary cross-task metric; NDCG@8 on min-max EIG relevance; pairwise = fraction of candidate pairs (|dEIG| > tol) ordered like the EIG.  Paired contrasts: episode-clustered bootstrap (10,000 resamples), 95 % percentile CI, two-sided bootstrap p.

## Table 1 — source validation manipulation check (plan section 20)

| Model | source_movie_val: norm regret ↓ / Top-1 ↑ / NDCG ↑ / max letter share | source_word_val: norm regret ↓ / Top-1 ↑ / NDCG ↑ / max letter share | source_movie_val_teacher: norm regret ↓ / Top-1 ↑ / NDCG ↑ / max letter share | source_word_val_teacher: norm regret ↓ / Top-1 ↑ / NDCG ↑ / max letter share |
|---|---|---|---|---|
| Base Llama-3.1-8B-Instruct | 0.474 / 0.134 / 0.816 / 0.344 | 0.395 / 0.216 / 0.845 / 0.248 | 0.428 / 0.155 / 0.823 / 0.343 | 0.384 / 0.273 / 0.844 / 0.280 |
| JOINT policy + Shuffled-EIG ranking (MW -> C; control) EPOCH 1 | 0.465 / 0.122 / 0.815 / 1.000 | 0.439 / 0.164 / 0.830 / 1.000 | 0.453 / 0.139 / 0.816 / 1.000 | 0.448 / 0.177 / 0.828 / 1.000 |
| JOINT policy + Hard-EIG ranking (MW -> C) EPOCH 1 | 0.448 / 0.125 / 0.820 / 1.000 | 0.416 / 0.225 / 0.831 / 1.000 | 0.479 / 0.129 / 0.810 / 1.000 | 0.480 / 0.195 / 0.819 / 1.000 |
| JOINT policy + Soft-EIG ranking (MW -> C; primary) EPOCH 1 | 0.329 / 0.280 / 0.868 / 0.479 | 0.182 / 0.425 / 0.933 / 0.506 | 0.306 / 0.328 / 0.875 / 0.485 | 0.222 / 0.323 / 0.927 / 0.454 |

## Table 2 — held-out EIG criterion transfer on `heldout_circuit` (rows < 100)

| Model | n | Top-1 ↑ | norm regret ↓ | NDCG@8 ↑ | pairwise ↑ | raw regret ↓ | EIG-history states: norm regret | random-history states: norm regret | max letter share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base Llama-3.1-8B-Instruct | 1262 | 0.184 | 0.529 | 0.783 | 0.442 | 0.3593 | 0.535 | 0.525 | 0.399 |
| JOINT policy + Shuffled-EIG ranking (MW -> C; control) EPOCH 1 | 1262 | 0.229 | 0.435 | 0.807 | 0.490 | 0.3020 | 0.440 | 0.431 | 1.000 |
| JOINT policy + Hard-EIG ranking (MW -> C) EPOCH 1 | 1262 | 0.250 | 0.417 | 0.810 | 0.490 | 0.2901 | 0.442 | 0.400 | 1.000 |
| JOINT policy + Soft-EIG ranking (MW -> C; primary) EPOCH 1 | 1262 | 0.185 | 0.517 | 0.787 | 0.415 | 0.3217 | 0.578 | 0.474 | 0.788 |

Chance Top-1 on this bank (mean fraction of tied-optimal candidates): 0.243; low-contrast sets excluded: 338.

## Table 3 — paired contrasts on `heldout_circuit` (B − A)

| B − A | examples / episodes | Δ norm regret ↓ | Δ Top-1 ↑ | Δ NDCG ↑ | Δ pairwise ↑ |
|---|---:|---|---|---|---|
| joint_soft - base | 1262 / 100 | -0.012 [-0.047, +0.022] (p 0.487) | +0.001 [-0.027, +0.028] (p 0.986) | +0.004 [-0.006, +0.014] (p 0.387) | -0.027 [-0.045, -0.010] (p 0.0026) |
| joint_soft - joint_shuffled | 1262 / 100 | +0.082 [+0.051, +0.112] (p 0.0001) | -0.044 [-0.076, -0.012] (p 0.0076) | -0.020 [-0.029, -0.011] (p 0.0001) | -0.075 [-0.090, -0.061] (p 0.0001) |
| joint_soft - joint_hard | 1262 / 100 | +0.100 [+0.084, +0.116] (p 0.0001) | -0.066 [-0.080, -0.053] (p 0.0001) | -0.023 [-0.028, -0.019] (p 0.0001) | -0.076 [-0.087, -0.065] (p 0.0001) |
| joint_hard - base | 1262 / 100 | -0.112 [-0.146, -0.078] (p 0.0001) | +0.067 [+0.036, +0.097] (p 0.0001) | +0.028 [+0.018, +0.037] (p 0.0001) | +0.048 [+0.031, +0.066] (p 0.0001) |
| joint_shuffled - base | 1262 / 100 | -0.094 [-0.130, -0.059] (p 0.0001) | +0.045 [+0.019, +0.073] (p 0.0014) | +0.024 [+0.014, +0.034] (p 0.0001) | +0.048 [+0.031, +0.064] (p 0.0001) |

## Interpretation (plan section 27 rules, applied mechanically)

Case no Soft-EIG result yet.

Limits (amendment 6): this tests valuation among 8 given legal actions only; the free-form Stage 3a negative (repetition beyond the source horizon, no read-out) stands regardless; one seed per condition; the preliminary bank is rows 0-99 of one held-out task.
