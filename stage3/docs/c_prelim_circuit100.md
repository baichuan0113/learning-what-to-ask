# PRELIMINARY TRACK C held-out circuit result, official rows 0-99 (paired vs the Track C base; regenerated 2026-09-17 06:10 CDT with distinct base labels)

Rows 0–99; per-episode means; paired statistics vs the base on the rows both conditions have.

| Condition | rows | success_at_18 | bit_accuracy | eig_regret | eig_optimal_rate | identified_at_18 | valid_rate | repeat_rate | foreign_rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (Track C: c protocol, canonical prompt) | 100 / 100 | 0.000 | 0.259 | 0.279 | 0.373 | 0.600 | 0.951 | 0.004 | n/a |
| S3A-c movie+word student (Track C) | 100 / 100 | 0.000 | 0.330 | 0.558 | 0.084 | 0.020 | 0.594 | 0.404 | n/a |
| S3A movie+word student (Track N, s3) | 100 / 100 | 0.000 | 0.019 | 0.467 | 0.120 | 0.100 | 0.762 | 0.238 | 0.000 |
| Base (Track N: s3 protocol, frozen prompt) | 100 / 100 | 0.000 | 0.485 | 0.306 | 0.234 | 0.450 | 0.884 | 0.002 | 0.000 |
| P0 movie student (s3) | 100 / 100 | 0.000 | 0.383 | 0.405 | 0.111 | 0.200 | 0.763 | 0.237 | 0.000 |
| P0 word student (s3) | 100 / 100 | 0.000 | 0.177 | 0.567 | 0.054 | 0.050 | 0.613 | 0.300 | 1.000 |
| Stage-2 in-domain ELBO+EIG (v1) | 100 / 100 | 0.920 | 0.996 | 0.018 | 0.939 | 0.990 | 1.000 | 0.000 | n/a |

## Paired vs the base (same rows)

| Condition | paired rows | metric | diff (cond − base) [95 % CI] | test |
|---|---:|---|---|---|
| S3A-c movie+word student (Track C) | 100 | success_at_18 | +0.000 [+0.000, +0.000] | McNemar exact p = 1.00e+00 (0 cond only / 0 base only) |
| S3A-c movie+word student (Track C) | 100 | bit_accuracy | +0.070 [+0.003, +0.136] | Wilcoxon p = 6.17e-02 |
| S3A-c movie+word student (Track C) | 100 | eig_regret | +0.279 [+0.247, +0.311] | Wilcoxon p = 1.96e-17 |
| S3A-c movie+word student (Track C) | 100 | eig_optimal_rate | -0.289 [-0.322, -0.258] | Wilcoxon p = 1.93e-17 |
| S3A-c movie+word student (Track C) | 100 | identified_at_18 | -0.580 [-0.690, -0.470] | McNemar exact p = 8.47e-16 (2 cond only / 60 base only) |
| S3A-c movie+word student (Track C) | 100 | valid_rate | -0.357 [-0.376, -0.336] | Wilcoxon p = 6.68e-18 |
| S3A-c movie+word student (Track C) | 100 | repeat_rate | +0.400 [+0.384, +0.416] | Wilcoxon p = 2.71e-18 |
| S3A movie+word student (Track N, s3) | 100 | success_at_18 | +0.000 [+0.000, +0.000] | McNemar exact p = 1.00e+00 (0 cond only / 0 base only) |
| S3A movie+word student (Track N, s3) | 100 | bit_accuracy | -0.240 [-0.296, -0.185] | Wilcoxon p = 3.03e-09 |
| S3A movie+word student (Track N, s3) | 100 | eig_regret | +0.189 [+0.156, +0.221] | Wilcoxon p = 3.42e-14 |
| S3A movie+word student (Track N, s3) | 100 | eig_optimal_rate | -0.253 [-0.282, -0.224] | Wilcoxon p = 2.86e-17 |
| S3A movie+word student (Track N, s3) | 100 | identified_at_18 | -0.500 [-0.610, -0.390] | McNemar exact p = 3.17e-12 (4 cond only / 54 base only) |
| S3A movie+word student (Track N, s3) | 100 | valid_rate | -0.188 [-0.212, -0.163] | Wilcoxon p = 4.18e-15 |
| S3A movie+word student (Track N, s3) | 100 | repeat_rate | +0.234 [+0.217, +0.251] | Wilcoxon p = 2.74e-18 |
| Base (Track N: s3 protocol, frozen prompt) | 100 | success_at_18 | +0.000 [+0.000, +0.000] | McNemar exact p = 1.00e+00 (0 cond only / 0 base only) |
| Base (Track N: s3 protocol, frozen prompt) | 100 | bit_accuracy | +0.226 [+0.155, +0.294] | Wilcoxon p = 1.42e-07 |
| Base (Track N: s3 protocol, frozen prompt) | 100 | eig_regret | +0.027 [-0.006, +0.060] | Wilcoxon p = 1.19e-01 |
| Base (Track N: s3 protocol, frozen prompt) | 100 | eig_optimal_rate | -0.139 [-0.173, -0.105] | Wilcoxon p = 2.84e-10 |
| Base (Track N: s3 protocol, frozen prompt) | 100 | identified_at_18 | -0.150 [-0.300, +0.000] | McNemar exact p = 7.22e-02 (23 cond only / 38 base only) |
| Base (Track N: s3 protocol, frozen prompt) | 100 | valid_rate | -0.067 [-0.084, -0.048] | Wilcoxon p = 4.47e-09 |
| Base (Track N: s3 protocol, frozen prompt) | 100 | repeat_rate | -0.002 [-0.005, +0.002] | Wilcoxon p = 5.49e-01 |
| P0 movie student (s3) | 100 | success_at_18 | +0.000 [+0.000, +0.000] | McNemar exact p = 1.00e+00 (0 cond only / 0 base only) |
| P0 movie student (s3) | 100 | bit_accuracy | +0.124 [+0.065, +0.184] | Wilcoxon p = 6.40e-04 |
| P0 movie student (s3) | 100 | eig_regret | +0.126 [+0.097, +0.156] | Wilcoxon p = 2.27e-11 |
| P0 movie student (s3) | 100 | eig_optimal_rate | -0.263 [-0.292, -0.234] | Wilcoxon p = 1.98e-17 |
| P0 movie student (s3) | 100 | identified_at_18 | -0.400 [-0.510, -0.290] | McNemar exact p = 4.21e-09 (5 cond only / 45 base only) |
| P0 movie student (s3) | 100 | valid_rate | -0.188 [-0.207, -0.167] | Wilcoxon p = 3.26e-16 |
| P0 movie student (s3) | 100 | repeat_rate | +0.233 [+0.219, +0.247] | Wilcoxon p = 2.37e-18 |
| P0 word student (s3) | 100 | success_at_18 | +0.000 [+0.000, +0.000] | McNemar exact p = 1.00e+00 (0 cond only / 0 base only) |
| P0 word student (s3) | 100 | bit_accuracy | -0.082 [-0.146, -0.020] | Wilcoxon p = 9.39e-03 |
| P0 word student (s3) | 100 | eig_regret | +0.289 [+0.257, +0.320] | Wilcoxon p = 4.60e-17 |
| P0 word student (s3) | 100 | eig_optimal_rate | -0.319 [-0.348, -0.290] | Wilcoxon p = 7.74e-18 |
| P0 word student (s3) | 100 | identified_at_18 | -0.550 [-0.660, -0.440] | McNemar exact p = 3.29e-14 (3 cond only / 58 base only) |
| P0 word student (s3) | 100 | valid_rate | -0.337 [-0.359, -0.314] | Wilcoxon p = 7.57e-18 |
| P0 word student (s3) | 100 | repeat_rate | +0.296 [+0.270, +0.322] | Wilcoxon p = 6.29e-18 |
| Stage-2 in-domain ELBO+EIG (v1) | 100 | success_at_18 | +0.920 [+0.860, +0.970] | McNemar exact p = 4.04e-28 (92 cond only / 0 base only) |
| Stage-2 in-domain ELBO+EIG (v1) | 100 | bit_accuracy | +0.737 [+0.681, +0.790] | Wilcoxon p = 1.30e-18 |
| Stage-2 in-domain ELBO+EIG (v1) | 100 | eig_regret | -0.261 [-0.285, -0.235] | Wilcoxon p = 4.40e-18 |
| Stage-2 in-domain ELBO+EIG (v1) | 100 | eig_optimal_rate | +0.566 [+0.534, +0.597] | Wilcoxon p = 3.53e-18 |
| Stage-2 in-domain ELBO+EIG (v1) | 100 | identified_at_18 | +0.390 [+0.290, +0.490] | McNemar exact p = 3.64e-12 (39 cond only / 0 base only) |
| Stage-2 in-domain ELBO+EIG (v1) | 100 | valid_rate | +0.049 [+0.036, +0.065] | Wilcoxon p = 2.07e-09 |
| Stage-2 in-domain ELBO+EIG (v1) | 100 | repeat_rate | -0.004 [-0.007, -0.002] | Wilcoxon p = 1.56e-02 |
