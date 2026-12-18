# TRACK C circuit, official rows 0-299 (Slurm 531719 + 531720 COMPLETE): held-out S3A-c and the S3B-c / S3C-c source checks; paired vs the Track C base

Rows 0–299; per-episode means; paired statistics vs the base on the rows both conditions have.

| Condition | rows | success_at_18 | bit_accuracy | eig_regret | eig_optimal_rate | identified_at_18 | valid_rate | repeat_rate | foreign_rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (Track C: c protocol, canonical prompt) | 300 / 300 | 0.000 | 0.194 | 0.325 | 0.291 | 0.457 | 0.936 | 0.002 | n/a |
| S3A-c movie+word (Track C, HELD-OUT) | 300 / 300 | 0.000 | 0.397 | 0.540 | 0.150 | 0.047 | 0.587 | 0.393 | n/a |
| S3B-c movie+circuit (Track C, circuit is a SOURCE) | 300 / 300 | 0.797 | 0.990 | 0.028 | 0.920 | 0.993 | 1.000 | 0.000 | n/a |
| S3C-c circuit+word (Track C, circuit is a SOURCE) | 300 / 300 | 0.747 | 0.988 | 0.036 | 0.906 | 0.990 | 1.000 | 0.000 | n/a |
| S3A Track N (s3; rows 0-99 only) | 100 / 300 | 0.000 | 0.019 | 0.467 | 0.120 | 0.100 | 0.762 | 0.238 | 0.000 |
| Base (Track N: s3, frozen prompt) | 300 / 300 | 0.000 | 0.511 | 0.355 | 0.240 | 0.360 | 0.902 | 0.002 | 0.000 |
| P0 movie student (s3) | 300 / 300 | 0.000 | 0.456 | 0.431 | 0.167 | 0.160 | 0.778 | 0.222 | 0.000 |
| P0 word student (s3) | 300 / 300 | 0.000 | 0.292 | 0.580 | 0.129 | 0.053 | 0.546 | 0.226 | 0.999 |
| Stage-2 in-domain ELBO+EIG (v1) | 300 / 300 | 0.920 | 0.996 | 0.014 | 0.954 | 0.997 | 1.000 | 0.000 | n/a |
| Stage-2 in-domain ELBO+Random anchor (v1) | 300 / 300 | 0.500 | 0.955 | 0.310 | 0.310 | 0.567 | 1.000 | 0.000 | n/a |

## Paired vs the base (same rows)

| Condition | paired rows | metric | diff (cond − base) [95 % CI] | test |
|---|---:|---|---|---|
| S3A-c movie+word (Track C, HELD-OUT) | 300 | success_at_18 | +0.000 [+0.000, +0.000] | McNemar exact p = 1.00e+00 (0 cond only / 0 base only) |
| S3A-c movie+word (Track C, HELD-OUT) | 300 | bit_accuracy | +0.203 [+0.163, +0.241] | Wilcoxon p = 2.90e-17 |
| S3A-c movie+word (Track C, HELD-OUT) | 300 | eig_regret | +0.215 [+0.196, +0.235] | Wilcoxon p = 1.48e-42 |
| S3A-c movie+word (Track C, HELD-OUT) | 300 | eig_optimal_rate | -0.141 [-0.162, -0.119] | Wilcoxon p = 3.53e-25 |
| S3A-c movie+word (Track C, HELD-OUT) | 300 | identified_at_18 | -0.410 [-0.470, -0.350] | McNemar exact p = 1.86e-30 (7 cond only / 130 base only) |
| S3A-c movie+word (Track C, HELD-OUT) | 300 | valid_rate | -0.348 [-0.359, -0.337] | Wilcoxon p = 7.67e-51 |
| S3A-c movie+word (Track C, HELD-OUT) | 300 | repeat_rate | +0.391 [+0.377, +0.404] | Wilcoxon p = 2.54e-51 |
| S3B-c movie+circuit (Track C, circuit is a SOURCE) | 300 | success_at_18 | +0.797 [+0.750, +0.840] | McNemar exact p = 2.26e-72 (239 cond only / 0 base only) |
| S3B-c movie+circuit (Track C, circuit is a SOURCE) | 300 | bit_accuracy | +0.796 [+0.764, +0.828] | Wilcoxon p = 3.99e-53 |
| S3B-c movie+circuit (Track C, circuit is a SOURCE) | 300 | eig_regret | -0.297 [-0.313, -0.280] | Wilcoxon p = 1.81e-50 |
| S3B-c movie+circuit (Track C, circuit is a SOURCE) | 300 | eig_optimal_rate | +0.630 [+0.608, +0.651] | Wilcoxon p = 5.26e-51 |
| S3B-c movie+circuit (Track C, circuit is a SOURCE) | 300 | identified_at_18 | +0.537 [+0.480, +0.593] | McNemar exact p = 2.81e-47 (162 cond only / 1 base only) |
| S3B-c movie+circuit (Track C, circuit is a SOURCE) | 300 | valid_rate | +0.064 [+0.057, +0.071] | Wilcoxon p = 7.08e-36 |
| S3B-c movie+circuit (Track C, circuit is a SOURCE) | 300 | repeat_rate | -0.001 [-0.003, -0.000] | Wilcoxon p = 3.86e-02 |
| S3C-c circuit+word (Track C, circuit is a SOURCE) | 300 | success_at_18 | +0.747 [+0.697, +0.797] | McNemar exact p = 7.42e-68 (224 cond only / 0 base only) |
| S3C-c circuit+word (Track C, circuit is a SOURCE) | 300 | bit_accuracy | +0.793 [+0.761, +0.825] | Wilcoxon p = 1.36e-52 |
| S3C-c circuit+word (Track C, circuit is a SOURCE) | 300 | eig_regret | -0.288 [-0.305, -0.272] | Wilcoxon p = 1.15e-50 |
| S3C-c circuit+word (Track C, circuit is a SOURCE) | 300 | eig_optimal_rate | +0.616 [+0.594, +0.637] | Wilcoxon p = 5.31e-51 |
| S3C-c circuit+word (Track C, circuit is a SOURCE) | 300 | identified_at_18 | +0.533 [+0.477, +0.590] | McNemar exact p = 5.58e-47 (161 cond only / 1 base only) |
| S3C-c circuit+word (Track C, circuit is a SOURCE) | 300 | valid_rate | +0.064 [+0.057, +0.071] | Wilcoxon p = 9.68e-36 |
| S3C-c circuit+word (Track C, circuit is a SOURCE) | 300 | repeat_rate | -0.001 [-0.003, -0.000] | Wilcoxon p = 3.86e-02 |
| S3A Track N (s3; rows 0-99 only) | 100 | success_at_18 | +0.000 [+0.000, +0.000] | McNemar exact p = 1.00e+00 (0 cond only / 0 base only) |
| S3A Track N (s3; rows 0-99 only) | 100 | bit_accuracy | -0.240 [-0.296, -0.185] | Wilcoxon p = 3.03e-09 |
| S3A Track N (s3; rows 0-99 only) | 100 | eig_regret | +0.189 [+0.156, +0.221] | Wilcoxon p = 3.42e-14 |
| S3A Track N (s3; rows 0-99 only) | 100 | eig_optimal_rate | -0.253 [-0.282, -0.224] | Wilcoxon p = 2.86e-17 |
| S3A Track N (s3; rows 0-99 only) | 100 | identified_at_18 | -0.500 [-0.610, -0.390] | McNemar exact p = 3.17e-12 (4 cond only / 54 base only) |
| S3A Track N (s3; rows 0-99 only) | 100 | valid_rate | -0.188 [-0.212, -0.163] | Wilcoxon p = 4.18e-15 |
| S3A Track N (s3; rows 0-99 only) | 100 | repeat_rate | +0.234 [+0.217, +0.251] | Wilcoxon p = 2.74e-18 |
| Base (Track N: s3, frozen prompt) | 300 | success_at_18 | +0.000 [+0.000, +0.000] | McNemar exact p = 1.00e+00 (0 cond only / 0 base only) |
| Base (Track N: s3, frozen prompt) | 300 | bit_accuracy | +0.317 [+0.277, +0.357] | Wilcoxon p = 1.81e-28 |
| Base (Track N: s3, frozen prompt) | 300 | eig_regret | +0.030 [+0.012, +0.049] | Wilcoxon p = 5.71e-03 |
| Base (Track N: s3, frozen prompt) | 300 | eig_optimal_rate | -0.051 [-0.073, -0.029] | Wilcoxon p = 3.65e-05 |
| Base (Track N: s3, frozen prompt) | 300 | identified_at_18 | -0.097 [-0.173, -0.017] | McNemar exact p = 2.24e-02 (61 cond only / 90 base only) |
| Base (Track N: s3, frozen prompt) | 300 | valid_rate | -0.034 [-0.043, -0.024] | Wilcoxon p = 1.16e-07 |
| Base (Track N: s3, frozen prompt) | 300 | repeat_rate | +0.001 [-0.001, +0.002] | Wilcoxon p = 5.49e-01 |
| P0 movie student (s3) | 300 | success_at_18 | +0.000 [+0.000, +0.000] | McNemar exact p = 1.00e+00 (0 cond only / 0 base only) |
| P0 movie student (s3) | 300 | bit_accuracy | +0.262 [+0.225, +0.300] | Wilcoxon p = 9.17e-25 |
| P0 movie student (s3) | 300 | eig_regret | +0.107 [+0.088, +0.125] | Wilcoxon p = 1.96e-23 |
| P0 movie student (s3) | 300 | eig_optimal_rate | -0.123 [-0.146, -0.101] | Wilcoxon p = 6.64e-19 |
| P0 movie student (s3) | 300 | identified_at_18 | -0.297 [-0.363, -0.233] | McNemar exact p = 5.07e-16 (20 cond only / 109 base only) |
| P0 movie student (s3) | 300 | valid_rate | -0.158 [-0.168, -0.147] | Wilcoxon p = 4.85e-47 |
| P0 movie student (s3) | 300 | repeat_rate | +0.220 [+0.213, +0.227] | Wilcoxon p = 1.10e-51 |
| P0 word student (s3) | 300 | success_at_18 | +0.000 [+0.000, +0.000] | McNemar exact p = 1.00e+00 (0 cond only / 0 base only) |
| P0 word student (s3) | 300 | bit_accuracy | +0.097 [+0.054, +0.140] | Wilcoxon p = 8.96e-05 |
| P0 word student (s3) | 300 | eig_regret | +0.256 [+0.234, +0.277] | Wilcoxon p = 5.72e-44 |
| P0 word student (s3) | 300 | eig_optimal_rate | -0.162 [-0.184, -0.139] | Wilcoxon p = 2.41e-29 |
| P0 word student (s3) | 300 | identified_at_18 | -0.403 [-0.463, -0.343] | McNemar exact p = 1.32e-30 (6 cond only / 127 base only) |
| P0 word student (s3) | 300 | valid_rate | -0.390 [-0.409, -0.370] | Wilcoxon p = 1.06e-50 |
| P0 word student (s3) | 300 | repeat_rate | +0.224 [+0.207, +0.242] | Wilcoxon p = 3.18e-41 |
| Stage-2 in-domain ELBO+EIG (v1) | 300 | success_at_18 | +0.920 [+0.887, +0.950] | McNemar exact p = 1.65e-83 (276 cond only / 0 base only) |
| Stage-2 in-domain ELBO+EIG (v1) | 300 | bit_accuracy | +0.801 [+0.769, +0.833] | Wilcoxon p = 7.64e-54 |
| Stage-2 in-domain ELBO+EIG (v1) | 300 | eig_regret | -0.310 [-0.326, -0.295] | Wilcoxon p = 6.66e-51 |
| Stage-2 in-domain ELBO+EIG (v1) | 300 | eig_optimal_rate | +0.663 [+0.642, +0.683] | Wilcoxon p = 4.90e-51 |
| Stage-2 in-domain ELBO+EIG (v1) | 300 | identified_at_18 | +0.540 [+0.483, +0.597] | McNemar exact p = 3.42e-49 (162 cond only / 0 base only) |
| Stage-2 in-domain ELBO+EIG (v1) | 300 | valid_rate | +0.064 [+0.058, +0.071] | Wilcoxon p = 6.11e-36 |
| Stage-2 in-domain ELBO+EIG (v1) | 300 | repeat_rate | -0.002 [-0.003, -0.001] | Wilcoxon p = 1.95e-03 |
| Stage-2 in-domain ELBO+Random anchor (v1) | 300 | success_at_18 | +0.500 [+0.443, +0.557] | McNemar exact p = 1.40e-45 (150 cond only / 0 base only) |
| Stage-2 in-domain ELBO+Random anchor (v1) | 300 | bit_accuracy | +0.760 [+0.728, +0.793] | Wilcoxon p = 1.33e-51 |
| Stage-2 in-domain ELBO+Random anchor (v1) | 300 | eig_regret | -0.015 [-0.033, +0.003] | Wilcoxon p = 4.72e-02 |
| Stage-2 in-domain ELBO+Random anchor (v1) | 300 | eig_optimal_rate | +0.020 [-0.002, +0.041] | Wilcoxon p = 1.19e-01 |
| Stage-2 in-domain ELBO+Random anchor (v1) | 300 | identified_at_18 | +0.110 [+0.047, +0.173] | McNemar exact p = 1.49e-03 (68 cond only / 35 base only) |
| Stage-2 in-domain ELBO+Random anchor (v1) | 300 | valid_rate | +0.064 [+0.058, +0.071] | Wilcoxon p = 6.11e-36 |
| Stage-2 in-domain ELBO+Random anchor (v1) | 300 | repeat_rate | -0.002 [-0.003, -0.001] | Wilcoxon p = 1.95e-03 |
