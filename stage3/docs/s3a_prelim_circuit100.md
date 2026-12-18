# PRELIMINARY S3A held-out circuit result, official rows 0-99 (refreshed 2026-09-16 20:45 CDT: P0 word student rows complete)

Rows 0–99; per-episode means; paired statistics vs the base on the rows both conditions have.

| Condition | rows | success_at_18 | bit_accuracy | eig_regret | eig_optimal_rate | identified_at_18 | valid_rate | repeat_rate | foreign_rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (s3) | 100 / 100 | 0.000 | 0.485 | 0.306 | 0.234 | 0.450 | 0.884 | 0.002 | 0.000 |
| S3A movie+word student | 100 / 100 | 0.000 | 0.019 | 0.467 | 0.120 | 0.100 | 0.762 | 0.238 | 0.000 |
| P0 movie student | 100 / 100 | 0.000 | 0.383 | 0.405 | 0.111 | 0.200 | 0.763 | 0.237 | 0.000 |
| P0 word student | 100 / 100 | 0.000 | 0.177 | 0.567 | 0.054 | 0.050 | 0.613 | 0.300 | 1.000 |

## Paired vs the base (same rows)

| Condition | paired rows | metric | diff (cond − base) [95 % CI] | test |
|---|---:|---|---|---|
| S3A movie+word student | 100 | success_at_18 | +0.000 [+0.000, +0.000] | McNemar exact p = 1.00e+00 (0 cond only / 0 base only) |
| S3A movie+word student | 100 | bit_accuracy | -0.466 [-0.512, -0.416] | Wilcoxon p = 9.78e-16 |
| S3A movie+word student | 100 | eig_regret | +0.162 [+0.136, +0.187] | Wilcoxon p = 1.04e-15 |
| S3A movie+word student | 100 | eig_optimal_rate | -0.114 [-0.134, -0.094] | Wilcoxon p = 1.22e-13 |
| S3A movie+word student | 100 | identified_at_18 | -0.350 [-0.470, -0.230] | McNemar exact p = 3.62e-07 (7 cond only / 42 base only) |
| S3A movie+word student | 100 | valid_rate | -0.122 [-0.141, -0.103] | Wilcoxon p = 5.05e-16 |
| S3A movie+word student | 100 | repeat_rate | +0.236 [+0.219, +0.252] | Wilcoxon p = 2.71e-18 |
| P0 movie student | 100 | success_at_18 | +0.000 [+0.000, +0.000] | McNemar exact p = 1.00e+00 (0 cond only / 0 base only) |
| P0 movie student | 100 | bit_accuracy | -0.102 [-0.162, -0.040] | Wilcoxon p = 3.52e-04 |
| P0 movie student | 100 | eig_regret | +0.099 [+0.069, +0.129] | Wilcoxon p = 2.34e-09 |
| P0 movie student | 100 | eig_optimal_rate | -0.123 [-0.149, -0.099] | Wilcoxon p = 2.07e-12 |
| P0 movie student | 100 | identified_at_18 | -0.250 [-0.370, -0.130] | McNemar exact p = 1.12e-04 (8 cond only / 33 base only) |
| P0 movie student | 100 | valid_rate | -0.121 [-0.139, -0.103] | Wilcoxon p = 6.01e-16 |
| P0 movie student | 100 | repeat_rate | +0.235 [+0.221, +0.248] | Wilcoxon p = 2.26e-18 |
| P0 word student | 100 | success_at_18 | +0.000 [+0.000, +0.000] | McNemar exact p = 1.00e+00 (0 cond only / 0 base only) |
| P0 word student | 100 | bit_accuracy | -0.308 [-0.365, -0.248] | Wilcoxon p = 5.63e-13 |
| P0 word student | 100 | eig_regret | +0.262 [+0.232, +0.290] | Wilcoxon p = 4.60e-17 |
| P0 word student | 100 | eig_optimal_rate | -0.179 [-0.202, -0.158] | Wilcoxon p = 4.91e-17 |
| P0 word student | 100 | identified_at_18 | -0.400 [-0.500, -0.300] | McNemar exact p = 1.13e-10 (2 cond only / 42 base only) |
| P0 word student | 100 | valid_rate | -0.271 [-0.288, -0.253] | Wilcoxon p = 2.96e-18 |
| P0 word student | 100 | repeat_rate | +0.298 [+0.272, +0.323] | Wilcoxon p = 4.36e-18 |
