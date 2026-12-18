# movie: backbone x format x seed on 200 shared official rows (first rows of the frozen manifest)

Primary metric: **success_at_10** (higher is better). Cells: mean [95% CI] (n). Paired columns: difference on identical episodes [paired bootstrap 95% CI], exact McNemar p and discordant counts for binary metrics.

## success_at_10

| backbone | seed | base | A action-only | B belief scratchpad | B − A | A − base | B − base |
|---|---|---|---|---|---|---|---|
| Llama-3.1-8B | 0 | 4.0 [2.0, 7.7] (n=200) | 6.0 [3.5, 10.2] (n=200) | 29.5 [23.6, 36.2] (n=200) | +23.5 [+16.5, +30.5] p=2e-09 (56/9) n=200 | +2.0 [-2.5, +6.5] p=0.5 (12/8) n=200 | +25.5 [+18.5, +32.5] p=1e-10 (59/8) n=200 |
| Llama-3.1-8B | 1 | 4.0 [2.0, 7.7] (n=200) | 6.5 [3.8, 10.8] (n=200) | 29.0 [23.2, 35.6] (n=200) | +22.5 [+16.0, +29.0] p=5.7e-10 (51/6) n=200 | +2.5 [-2.0, +7.0] p=0.38 (13/8) n=200 | +25.0 [+18.0, +32.0] p=7.6e-11 (57/7) n=200 |
| Qwen3-8B | 0 | 2.0 [0.8, 5.0] (n=200) | 8.5 [5.4, 13.2] (n=200) | 27.0 [21.3, 33.5] (n=200) | +18.5 [+11.0, +25.5] p=2e-06 (49/12) n=200 | +6.5 [+2.5, +11.0] p=0.0072 (17/4) n=200 | +25.0 [+18.5, +31.5] p=3.2e-12 (54/4) n=200 |
| Llama-3.2-3B | 0 | 6.5 [3.8, 10.8] (n=200) | 4.5 [2.4, 8.3] (n=200) | 15.5 [11.1, 21.2] (n=200) | +11.0 [+5.5, +17.0] p=0.00047 (30/8) n=200 | -2.0 [-7.0, +2.5] p=0.52 (9/13) n=200 | +9.0 [+3.0, +15.5] p=0.0096 (31/13) n=200 |

## norm_rank

| backbone | seed | base | A action-only | B belief scratchpad | B − A | A − base | B − base |
|---|---|---|---|---|---|---|---|
| Llama-3.1-8B | 0 | 0.434 [0.397, 0.474] (n=200) | 0.358 [0.319, 0.397] (n=200) | 0.083 [0.067, 0.101] (n=200) | -0.275 [-0.314, -0.234] n=200 | -0.076 [-0.128, -0.026] n=200 | -0.351 [-0.392, -0.312] n=200 |
| Llama-3.1-8B | 1 | 0.434 [0.397, 0.474] (n=200) | 0.366 [0.327, 0.406] (n=200) | 0.112 [0.091, 0.135] (n=200) | -0.254 [-0.298, -0.209] n=200 | -0.068 [-0.116, -0.020] n=200 | -0.322 [-0.367, -0.277] n=200 |
| Qwen3-8B | 0 | 0.475 [0.433, 0.516] (n=200) | 0.399 [0.357, 0.443] (n=200) | 0.113 [0.092, 0.135] (n=200) | -0.286 [-0.336, -0.237] n=200 | -0.075 [-0.137, -0.014] n=200 | -0.362 [-0.407, -0.318] n=200 |
| Llama-3.2-3B | 0 | 0.397 [0.359, 0.436] (n=200) | 0.386 [0.346, 0.426] (n=200) | 0.196 [0.166, 0.227] (n=200) | -0.190 [-0.241, -0.140] n=200 | -0.011 [-0.067, +0.043] n=200 | -0.201 [-0.251, -0.149] n=200 |

## Format health (parse-ok rate / truncated-output rate)

| backbone | seed | base | A | B |
|---|---|---|---|---|
| Llama-3.1-8B | 0 | 1.00 / 0.00 (n=200) | 1.00 / 0.00 (n=200) | 1.00 / 0.00 (n=200) |
| Llama-3.1-8B | 1 | 1.00 / 0.00 (n=200) | 1.00 / 0.00 (n=200) | 1.00 / 0.00 (n=200) |
| Qwen3-8B | 0 | 1.00 / 0.00 (n=200) | 1.00 / 0.00 (n=200) | 1.00 / 0.00 (n=200) |
| Llama-3.2-3B | 0 | 1.00 / 0.00 (n=200) | 1.00 / 0.00 (n=200) | 1.00 / 0.00 (n=200) |

## Seed spread on Llama-3.1-8B (seed 0 vs seed 1, same rows)

| metric:format | seed 0 | seed 1 | abs diff |
|---|---|---|---|
| success_at_10:A | 0.060 | 0.065 | 0.005 |
| success_at_10:B | 0.295 | 0.290 | 0.005 |
| norm_rank:A | 0.358 | 0.366 | 0.008 |
| norm_rank:B | 0.083 | 0.112 | 0.029 |

Sources: Llama-3.1-8B seed 0: sliced from the complete seed-0 runs; Llama-3.1-8B seed 1: outputs/stage2_movie/eval_rebuttal_official200_llama31_8b_seed1; Qwen3-8B seed 0: outputs/stage2_movie/eval_rebuttal_official200_qwen3_8b; Llama-3.2-3B seed 0: outputs/stage2_movie/eval_rebuttal_official200_llama32_3b
