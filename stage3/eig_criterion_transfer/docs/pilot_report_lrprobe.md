# Stage 3b LR-probe (lr 1e-3): MW -> Circuit, rows 0-99

Generated 2026-09-17T18:27:06-0500 from `outputs/eval/circuit_pilot_rows100_lrprobe/results.json`.  Metrics on the contrast examples (EIG spread >= 1e-3); Top-1 is tie-aware; normalized EIG regret = (g_max - g_chosen) / (g_max - g_min) is the primary cross-task metric; NDCG@8 on min-max EIG relevance; pairwise = fraction of candidate pairs (|dEIG| > tol) ordered like the EIG.  Paired contrasts: episode-clustered bootstrap (10,000 resamples), 95 % percentile CI, two-sided bootstrap p.

## Table 1 — source validation manipulation check (plan section 20)

| Model | source_movie_val: norm regret ↓ / Top-1 ↑ / NDCG ↑ / max letter share | source_word_val: norm regret ↓ / Top-1 ↑ / NDCG ↑ / max letter share | source_movie_val_teacher: norm regret ↓ / Top-1 ↑ / NDCG ↑ / max letter share | source_word_val_teacher: norm regret ↓ / Top-1 ↑ / NDCG ↑ / max letter share |
|---|---|---|---|---|
| Base Llama-3.1-8B-Instruct | 0.474 / 0.134 / 0.816 / 0.344 | 0.395 / 0.216 / 0.845 / 0.248 | 0.428 / 0.155 / 0.823 / 0.343 | 0.384 / 0.273 / 0.844 / 0.280 |
| Soft-EIG lr 1e-3 EPOCH 1 (probe) | 0.467 / 0.126 / 0.814 / 1.000 | 0.463 / 0.188 / 0.826 / 1.000 | 0.489 / 0.125 / 0.807 / 1.000 | 0.431 / 0.203 / 0.832 / 1.000 |
| Soft-EIG lr 1e-3 best-by-val (probe) | – | – | – | – |

## Table 2 — held-out EIG criterion transfer on `heldout_circuit` (rows < 100)

| Model | n | Top-1 ↑ | norm regret ↓ | NDCG@8 ↑ | pairwise ↑ | raw regret ↓ | EIG-history states: norm regret | random-history states: norm regret | max letter share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base Llama-3.1-8B-Instruct | 1262 | 0.184 | 0.529 | 0.783 | 0.442 | 0.3593 | 0.535 | 0.525 | 0.399 |
| Soft-EIG lr 1e-3 EPOCH 1 (probe) | 1262 | 0.218 | 0.443 | 0.807 | 0.494 | 0.3051 | 0.464 | 0.428 | 1.000 |

Chance Top-1 on this bank (mean fraction of tied-optimal candidates): 0.243; low-contrast sets excluded: 338.

## Table 3 — paired contrasts on `heldout_circuit` (B − A)

| B − A | examples / episodes | Δ norm regret ↓ | Δ Top-1 ↑ | Δ NDCG ↑ | Δ pairwise ↑ |
|---|---:|---|---|---|---|
| soft_lr1e3_ep1 - base | 1262 / 100 | -0.086 [-0.116, -0.055] (p 0.0001) | +0.034 [+0.006, +0.062] (p 0.021) | +0.024 [+0.015, +0.033] (p 0.0001) | +0.052 [+0.037, +0.067] (p 0.0001) |

## Interpretation (plan section 27 rules, applied mechanically)

Case no Soft-EIG result yet.

Limits (amendment 6): this tests valuation among 8 given legal actions only; the free-form Stage 3a negative (repetition beyond the source horizon, no read-out) stands regardless; one seed per condition; the preliminary bank is rows 0-99 of one held-out task.
