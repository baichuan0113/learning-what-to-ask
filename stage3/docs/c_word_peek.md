# PEEK (job 531721 still running): Track C word, official rows 0-399, per-episode means; paired vs the Track C base on the rows both have

Rows 0–399; per-episode means; paired statistics vs the base on the rows both conditions have.

| Condition | rows | mean_attempts | success_at_3 | exact_eig_regret | exact_eig_optimal | isolated_by_3 | attempt_in_exact_set | valid_rate | repeat_rate | foreign_rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (Track C: c protocol, canonical prompt; PARTIAL) | 309 / 400 | 29.731 | 0.097 | 0.105 | 0.769 | 0.864 | 0.180 | 0.864 | 0.402 | n/a |
| S3B-c movie+circuit student (Track C, HELD-OUT) | 400 / 400 | 29.960 | 0.075 | 0.118 | 0.773 | 0.938 | 0.151 | 0.992 | 0.502 | n/a |
| S3A-c (word is a SOURCE; PARTIAL) | 300 / 400 | 2.663 | 0.907 | 0.190 | 0.552 | 1.000 | 0.984 | 0.994 | 0.001 | n/a |
| S3C-c (word is a SOURCE; PARTIAL) | 205 / 400 | 3.956 | 0.854 | 0.154 | 0.527 | 0.976 | 0.925 | 0.978 | 0.020 | n/a |
| Stage-2 in-domain ELBO+EIG v2 | 400 / 400 | 3.373 | 0.917 | 0.167 | 0.603 | 0.995 | 0.944 | 0.998 | 0.019 | n/a |
| Stage-2 in-domain ELBO+Random v2 anchor | 400 / 400 | 3.147 | 0.713 | 0.303 | 0.478 | 0.892 | 0.722 | 1.000 | 0.002 | n/a |
| Base (Track N: s3, frozen prompt) | 400 / 400 | 31.247 | 0.062 | 0.182 | 0.640 | 0.800 | 0.147 | 0.849 | 0.458 | 0.000 |
| P0 circuit student (s3) | 400 / 400 | 27.070 | 0.060 | 0.125 | 0.792 | 0.802 | 0.175 | 0.851 | 0.203 | 0.000 |
| P0 movie student (s3) | 400 / 400 | 33.367 | 0.083 | 0.133 | 0.727 | 0.945 | 0.133 | 1.000 | 0.671 | 0.000 |

## Paired vs the base (same rows)

| Condition | paired rows | metric | diff (cond − base) [95 % CI] | test |
|---|---:|---|---|---|
| S3B-c movie+circuit student (Track C, HELD-OUT) | 309 | mean_attempts | +0.230 [-1.492, +1.935] | Wilcoxon p = 8.46e-01 |
| S3B-c movie+circuit student (Track C, HELD-OUT) | 309 | success_at_3 | -0.013 [-0.052, +0.026] | McNemar exact p = 6.27e-01 (17 cond only / 21 base only) |
| S3B-c movie+circuit student (Track C, HELD-OUT) | 309 | exact_eig_regret | +0.011 [-0.008, +0.029] | Wilcoxon p = 3.53e-04 |
| S3B-c movie+circuit student (Track C, HELD-OUT) | 309 | exact_eig_optimal | +0.003 [-0.028, +0.035] | Wilcoxon p = 6.56e-01 |
| S3B-c movie+circuit student (Track C, HELD-OUT) | 309 | isolated_by_3 | +0.055 [+0.010, +0.100] | McNemar exact p = 1.86e-02 (32 cond only / 15 base only) |
| S3B-c movie+circuit student (Track C, HELD-OUT) | 309 | attempt_in_exact_set | -0.022 [-0.052, +0.008] | Wilcoxon p = 1.05e-02 |
| S3B-c movie+circuit student (Track C, HELD-OUT) | 309 | valid_rate | +0.127 [+0.103, +0.152] | Wilcoxon p = 1.64e-22 |
| S3B-c movie+circuit student (Track C, HELD-OUT) | 309 | repeat_rate | +0.096 [+0.055, +0.138] | Wilcoxon p = 2.68e-06 |
| S3A-c (word is a SOURCE; PARTIAL) | 292 | mean_attempts | -27.045 [-28.860, -25.250] | Wilcoxon p = 8.64e-48 |
| S3A-c (word is a SOURCE; PARTIAL) | 292 | success_at_3 | +0.812 [+0.767, +0.856] | McNemar exact p = 9.06e-72 (237 cond only / 0 base only) |
| S3A-c (word is a SOURCE; PARTIAL) | 292 | exact_eig_regret | +0.079 [+0.054, +0.105] | Wilcoxon p = 3.06e-09 |
| S3A-c (word is a SOURCE; PARTIAL) | 292 | exact_eig_optimal | -0.214 [-0.251, -0.177] | Wilcoxon p = 7.29e-23 |
| S3A-c (word is a SOURCE; PARTIAL) | 292 | isolated_by_3 | +0.137 [+0.099, +0.178] | McNemar exact p = 1.82e-12 (40 cond only / 0 base only) |
| S3A-c (word is a SOURCE; PARTIAL) | 292 | attempt_in_exact_set | +0.802 [+0.768, +0.836] | Wilcoxon p = 7.85e-47 |
| S3A-c (word is a SOURCE; PARTIAL) | 292 | valid_rate | +0.130 [+0.105, +0.156] | Wilcoxon p = 3.20e-23 |
| S3A-c (word is a SOURCE; PARTIAL) | 292 | repeat_rate | -0.401 [-0.436, -0.367] | Wilcoxon p = 1.42e-37 |
| S3C-c (word is a SOURCE; PARTIAL) | 205 | mean_attempts | -26.112 [-28.371, -23.737] | Wilcoxon p = 7.71e-32 |
| S3C-c (word is a SOURCE; PARTIAL) | 205 | success_at_3 | +0.741 [+0.673, +0.805] | McNemar exact p = 3.69e-41 (156 cond only / 4 base only) |
| S3C-c (word is a SOURCE; PARTIAL) | 205 | exact_eig_regret | +0.062 [+0.039, +0.086] | Wilcoxon p = 2.47e-09 |
| S3C-c (word is a SOURCE; PARTIAL) | 205 | exact_eig_optimal | -0.246 [-0.288, -0.204] | Wilcoxon p = 4.85e-19 |
| S3C-c (word is a SOURCE; PARTIAL) | 205 | isolated_by_3 | +0.117 [+0.068, +0.171] | McNemar exact p = 1.93e-05 (28 cond only / 4 base only) |
| S3C-c (word is a SOURCE; PARTIAL) | 205 | attempt_in_exact_set | +0.736 [+0.684, +0.785] | Wilcoxon p = 1.78e-32 |
| S3C-c (word is a SOURCE; PARTIAL) | 205 | valid_rate | +0.131 [+0.100, +0.164] | Wilcoxon p = 6.26e-16 |
| S3C-c (word is a SOURCE; PARTIAL) | 205 | repeat_rate | -0.386 [-0.430, -0.339] | Wilcoxon p = 4.47e-25 |
| Stage-2 in-domain ELBO+EIG v2 | 309 | mean_attempts | -26.754 [-28.505, -25.042] | Wilcoxon p = 9.24e-50 |
| Stage-2 in-domain ELBO+EIG v2 | 309 | success_at_3 | +0.841 [+0.799, +0.883] | McNemar exact p = 7.10e-77 (261 cond only / 1 base only) |
| Stage-2 in-domain ELBO+EIG v2 | 309 | exact_eig_regret | +0.033 [+0.014, +0.052] | Wilcoxon p = 7.62e-07 |
| Stage-2 in-domain ELBO+EIG v2 | 309 | exact_eig_optimal | -0.139 [-0.174, -0.103] | Wilcoxon p = 2.62e-14 |
| Stage-2 in-domain ELBO+EIG v2 | 309 | isolated_by_3 | +0.136 [+0.097, +0.175] | McNemar exact p = 4.55e-13 (42 cond only / 0 base only) |
| Stage-2 in-domain ELBO+EIG v2 | 309 | attempt_in_exact_set | +0.786 [+0.753, +0.818] | Wilcoxon p = 2.67e-49 |
| Stage-2 in-domain ELBO+EIG v2 | 309 | valid_rate | +0.133 [+0.109, +0.157] | Wilcoxon p = 1.38e-25 |
| Stage-2 in-domain ELBO+EIG v2 | 309 | repeat_rate | -0.393 [-0.427, -0.360] | Wilcoxon p = 3.87e-39 |
| Stage-2 in-domain ELBO+Random v2 anchor | 309 | mean_attempts | -26.589 [-28.311, -24.903] | Wilcoxon p = 1.75e-49 |
| Stage-2 in-domain ELBO+Random v2 anchor | 309 | success_at_3 | +0.634 [+0.576, +0.689] | McNemar exact p = 5.56e-54 (200 cond only / 4 base only) |
| Stage-2 in-domain ELBO+Random v2 anchor | 309 | exact_eig_regret | +0.187 [+0.163, +0.211] | Wilcoxon p = 1.33e-36 |
| Stage-2 in-domain ELBO+Random v2 anchor | 309 | exact_eig_optimal | -0.287 [-0.317, -0.257] | Wilcoxon p = 1.78e-36 |
| Stage-2 in-domain ELBO+Random v2 anchor | 309 | isolated_by_3 | +0.029 [-0.019, +0.078] | McNemar exact p = 2.98e-01 (34 cond only / 25 base only) |
| Stage-2 in-domain ELBO+Random v2 anchor | 309 | attempt_in_exact_set | +0.548 [+0.511, +0.587] | Wilcoxon p = 1.76e-46 |
| Stage-2 in-domain ELBO+Random v2 anchor | 309 | valid_rate | +0.136 [+0.113, +0.160] | Wilcoxon p = 9.94e-27 |
| Stage-2 in-domain ELBO+Random v2 anchor | 309 | repeat_rate | -0.400 [-0.432, -0.367] | Wilcoxon p = 7.79e-40 |
| Base (Track N: s3, frozen prompt) | 309 | mean_attempts | +0.741 [-0.732, +2.230] | Wilcoxon p = 4.53e-01 |
| Base (Track N: s3, frozen prompt) | 309 | success_at_3 | -0.036 [-0.068, -0.003] | McNemar exact p = 5.22e-02 (8 cond only / 19 base only) |
| Base (Track N: s3, frozen prompt) | 309 | exact_eig_regret | +0.065 [+0.045, +0.085] | Wilcoxon p = 1.37e-11 |
| Base (Track N: s3, frozen prompt) | 309 | exact_eig_optimal | -0.100 [-0.134, -0.068] | Wilcoxon p = 1.18e-08 |
| Base (Track N: s3, frozen prompt) | 309 | isolated_by_3 | -0.049 [-0.091, -0.010] | McNemar exact p = 3.15e-02 (14 cond only / 29 base only) |
| Base (Track N: s3, frozen prompt) | 309 | attempt_in_exact_set | -0.027 [-0.052, -0.001] | Wilcoxon p = 9.01e-01 |
| Base (Track N: s3, frozen prompt) | 309 | valid_rate | -0.013 [-0.045, +0.020] | Wilcoxon p = 1.64e-01 |
| Base (Track N: s3, frozen prompt) | 309 | repeat_rate | +0.040 [+0.006, +0.074] | Wilcoxon p = 4.68e-02 |
| P0 circuit student (s3) | 309 | mean_attempts | -3.369 [-5.104, -1.689] | Wilcoxon p = 5.67e-05 |
| P0 circuit student (s3) | 309 | success_at_3 | -0.036 [-0.071, +0.000] | McNemar exact p = 7.08e-02 (10 cond only / 21 base only) |
| P0 circuit student (s3) | 309 | exact_eig_regret | +0.011 [-0.009, +0.030] | Wilcoxon p = 2.21e-02 |
| P0 circuit student (s3) | 309 | exact_eig_optimal | +0.030 [-0.000, +0.060] | Wilcoxon p = 3.51e-02 |
| P0 circuit student (s3) | 309 | isolated_by_3 | -0.045 [-0.094, +0.003] | McNemar exact p = 1.03e-01 (25 cond only / 39 base only) |
| P0 circuit student (s3) | 309 | attempt_in_exact_set | -0.001 [-0.028, +0.027] | Wilcoxon p = 4.10e-03 |
| P0 circuit student (s3) | 309 | valid_rate | +0.001 [-0.032, +0.034] | Wilcoxon p = 8.06e-01 |
| P0 circuit student (s3) | 309 | repeat_rate | -0.210 [-0.249, -0.173] | Wilcoxon p = 1.61e-20 |
| P0 movie student (s3) | 309 | mean_attempts | +2.838 [+1.071, +4.518] | Wilcoxon p = 2.29e-03 |
| P0 movie student (s3) | 309 | success_at_3 | -0.006 [-0.045, +0.032] | McNemar exact p = 8.68e-01 (17 cond only / 19 base only) |
| P0 movie student (s3) | 309 | exact_eig_regret | +0.018 [-0.002, +0.037] | Wilcoxon p = 1.17e-03 |
| P0 movie student (s3) | 309 | exact_eig_optimal | -0.010 [-0.040, +0.020] | Wilcoxon p = 2.85e-01 |
| P0 movie student (s3) | 309 | isolated_by_3 | +0.071 [+0.029, +0.113] | McNemar exact p = 1.64e-03 (34 cond only / 12 base only) |
| P0 movie student (s3) | 309 | attempt_in_exact_set | -0.039 [-0.070, -0.009] | Wilcoxon p = 4.36e-06 |
| P0 movie student (s3) | 309 | valid_rate | +0.135 [+0.112, +0.160] | Wilcoxon p = 7.08e-27 |
| P0 movie student (s3) | 309 | repeat_rate | +0.231 [+0.191, +0.270] | Wilcoxon p = 4.46e-25 |
