# circuit: backbone x format x seed on 100 shared official rows (stratified: row_idx % 3 == 0)

Primary metric: **success_at_18** (higher is better). Cells: mean [95% CI] (n). Paired columns: difference on identical episodes [paired bootstrap 95% CI], exact McNemar p and discordant counts for binary metrics.

## success_at_18

| backbone | seed | base | A action-only | B belief scratchpad | B − A | A − base | B − base |
|---|---|---|---|---|---|---|---|
| Llama-3.1-8B | 0 | 0.0 [0.0, 3.7] (n=100) | 92.0 [85.0, 95.9] (n=100) | 92.0 [85.0, 95.9] (n=100) | +0.0 [-7.0, +7.0] p=1 (6/6) n=100 | +92.0 [+86.0, +97.0] p=4e-28 (92/0) n=100 | +92.0 [+86.0, +97.0] p=4e-28 (92/0) n=100 |
| Llama-3.1-8B | 1 | 0.0 [0.0, 3.7] (n=100) | 94.0 [87.5, 97.2] (n=100) | 96.0 [90.2, 98.4] (n=100) | +2.0 [-4.0, +8.0] p=0.75 (6/4) n=100 | +94.0 [+89.0, +98.0] p=1e-28 (94/0) n=100 | +96.0 [+92.0, +99.0] p=2.5e-29 (96/0) n=100 |
| Qwen3-8B | 0 | 0.0 [0.0, 3.7] (n=100) | 91.0 [83.8, 95.2] (n=100) | 84.0 [75.6, 89.9] (n=100) | -7.0 [-16.0, +2.0] p=0.19 (7/14) n=100 | +91.0 [+85.0, +96.0] p=8.1e-28 (91/0) n=100 | +84.0 [+77.0, +91.0] p=1e-25 (84/0) n=100 |
| Llama-3.2-3B | 0 | 0.0 [0.0, 3.7] (n=100) | 81.0 [72.2, 87.5] (n=100) | 91.0 [83.8, 95.2] (n=100) | +10.0 [+1.0, +19.0] p=0.052 (16/6) n=100 | +81.0 [+73.0, +88.0] p=8.3e-25 (81/0) n=100 | +91.0 [+85.0, +96.0] p=8.1e-28 (91/0) n=100 |

## bit_accuracy_at_18

| backbone | seed | base | A action-only | B belief scratchpad | B − A | A − base | B − base |
|---|---|---|---|---|---|---|---|
| Llama-3.1-8B | 0 | 0.364 [0.310, 0.415] (n=100) | 0.995 [0.991, 0.998] (n=100) | 0.995 [0.991, 0.998] (n=100) | -0.000 [-0.004, +0.004] n=100 | +0.631 [+0.580, +0.685] n=100 | +0.631 [+0.580, +0.685] n=100 |
| Llama-3.1-8B | 1 | 0.364 [0.310, 0.415] (n=100) | 0.998 [0.995, 0.999] (n=100) | 0.997 [0.994, 1.000] (n=100) | -0.000 [-0.005, +0.003] n=100 | +0.634 [+0.583, +0.687] n=100 | +0.633 [+0.582, +0.687] n=100 |
| Qwen3-8B | 0 | 0.637 [0.608, 0.665] (n=100) | 0.996 [0.993, 0.998] (n=100) | 0.991 [0.987, 0.995] (n=100) | -0.005 [-0.010, +0.000] n=100 | +0.359 [+0.332, +0.387] n=100 | +0.354 [+0.326, +0.384] n=100 |
| Llama-3.2-3B | 0 | 0.635 [0.613, 0.657] (n=100) | 0.991 [0.988, 0.995] (n=100) | 0.995 [0.990, 0.998] (n=100) | +0.003 [-0.002, +0.008] n=100 | +0.356 [+0.335, +0.378] n=100 | +0.360 [+0.338, +0.382] n=100 |

## Format health (parse-ok rate / truncated-output rate)

| backbone | seed | base | A | B |
|---|---|---|---|---|
| Llama-3.1-8B | 0 | 0.66 / 0.97 (n=100) | 1.00 / 0.00 (n=100) | 1.00 / 0.00 (n=100) |
| Llama-3.1-8B | 1 | 0.66 / 0.97 (n=100) | 1.00 / 0.00 (n=100) | 1.00 / 0.01 (n=100) |
| Qwen3-8B | 0 | 1.00 / 0.00 (n=100) | 1.00 / 0.00 (n=100) | 1.00 / 0.00 (n=100) |
| Llama-3.2-3B | 0 | 1.00 / 0.00 (n=100) | 1.00 / 0.00 (n=100) | 1.00 / 0.00 (n=100) |

## Seed spread on Llama-3.1-8B (seed 0 vs seed 1, same rows)

| metric:format | seed 0 | seed 1 | abs diff |
|---|---|---|---|
| success_at_18:A | 0.920 | 0.940 | 0.020 |
| success_at_18:B | 0.920 | 0.960 | 0.040 |
| bit_accuracy_at_18:A | 0.995 | 0.998 | 0.003 |
| bit_accuracy_at_18:B | 0.995 | 0.997 | 0.002 |

Sources: Llama-3.1-8B seed 0: sliced from the complete seed-0 runs; Llama-3.1-8B seed 1: outputs/stage2_circuit/eval_rebuttal_official100_llama31_8b_seed1; Qwen3-8B seed 0: outputs/stage2_circuit/eval_rebuttal_official100_qwen3_8b; Llama-3.2-3B seed 0: outputs/stage2_circuit/eval_rebuttal_official100_llama32_3b
