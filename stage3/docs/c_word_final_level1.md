# TRACK C word, official rows 0-399 (Slurm 531721 COMPLETE): held-out S3B-c and the S3A-c / S3C-c source checks; paired vs the Track C base

Rows 0–399; per-episode means; paired statistics vs the base on the rows both conditions have.

| Condition | rows | mean_attempts | success_at_3 | exact_eig_regret | exact_eig_optimal | isolated_by_3 | attempt_in_exact_set | valid_rate | repeat_rate | foreign_rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (Track C: c protocol, canonical prompt) | 400 / 400 | 30.547 | 0.092 | 0.104 | 0.764 | 0.853 | 0.172 | 0.869 | 0.425 | n/a |
| S3B-c movie+circuit (Track C, HELD-OUT) | 400 / 400 | 29.960 | 0.075 | 0.118 | 0.773 | 0.938 | 0.151 | 0.992 | 0.502 | n/a |
| S3A-c movie+word (Track C, word is a SOURCE) | 400 / 400 | 2.868 | 0.897 | 0.215 | 0.551 | 1.000 | 0.978 | 0.995 | 0.006 | n/a |
| S3C-c circuit+word (Track C, word is a SOURCE) | 400 / 400 | 4.482 | 0.810 | 0.167 | 0.586 | 0.922 | 0.928 | 0.955 | 0.023 | n/a |
| Stage-2 in-domain ELBO+EIG v2 | 400 / 400 | 3.373 | 0.917 | 0.167 | 0.603 | 0.995 | 0.944 | 0.998 | 0.019 | n/a |
| Stage-2 in-domain ELBO+Random v2 anchor | 400 / 400 | 3.147 | 0.713 | 0.303 | 0.478 | 0.892 | 0.722 | 1.000 | 0.002 | n/a |
| Stage-2 in-domain ELBO+EIG action-only (v1) | 400 / 400 | 19.155 | 0.142 | 0.096 | 0.771 | 0.960 | 0.296 | 0.975 | 0.271 | n/a |
| Base (Track N: s3, frozen prompt) | 400 / 400 | 31.247 | 0.062 | 0.182 | 0.640 | 0.800 | 0.147 | 0.849 | 0.458 | 0.000 |
| P0 circuit student (s3) | 400 / 400 | 27.070 | 0.060 | 0.125 | 0.792 | 0.802 | 0.175 | 0.851 | 0.203 | 0.000 |
| P0 movie student (s3) | 400 / 400 | 33.367 | 0.083 | 0.133 | 0.727 | 0.945 | 0.133 | 1.000 | 0.671 | 0.000 |

## Paired vs the base (same rows)

| Condition | paired rows | metric | diff (cond − base) [95 % CI] | test |
|---|---:|---|---|---|
| S3B-c movie+circuit (Track C, HELD-OUT) | 400 | mean_attempts | -0.588 [-2.132, +0.930] | Wilcoxon p = 5.07e-01 |
| S3B-c movie+circuit (Track C, HELD-OUT) | 400 | success_at_3 | -0.018 [-0.050, +0.015] | McNemar exact p = 3.82e-01 (20 cond only / 27 base only) |
| S3B-c movie+circuit (Track C, HELD-OUT) | 400 | exact_eig_regret | +0.013 [-0.003, +0.029] | Wilcoxon p = 4.48e-05 |
| S3B-c movie+circuit (Track C, HELD-OUT) | 400 | exact_eig_optimal | +0.009 [-0.018, +0.036] | Wilcoxon p = 9.12e-01 |
| S3B-c movie+circuit (Track C, HELD-OUT) | 400 | isolated_by_3 | +0.085 [+0.048, +0.125] | McNemar exact p = 2.44e-05 (49 cond only / 15 base only) |
| S3B-c movie+circuit (Track C, HELD-OUT) | 400 | attempt_in_exact_set | -0.021 [-0.048, +0.006] | Wilcoxon p = 4.00e-03 |
| S3B-c movie+circuit (Track C, HELD-OUT) | 400 | valid_rate | +0.123 [+0.103, +0.144] | Wilcoxon p = 1.62e-29 |
| S3B-c movie+circuit (Track C, HELD-OUT) | 400 | repeat_rate | +0.077 [+0.039, +0.115] | Wilcoxon p = 7.85e-06 |
| S3A-c movie+word (Track C, word is a SOURCE) | 400 | mean_attempts | -27.680 [-29.172, -26.192] | Wilcoxon p = 1.05e-64 |
| S3A-c movie+word (Track C, word is a SOURCE) | 400 | success_at_3 | +0.805 [+0.765, +0.845] | McNemar exact p = 1.90e-95 (323 cond only / 1 base only) |
| S3A-c movie+word (Track C, word is a SOURCE) | 400 | exact_eig_regret | +0.111 [+0.090, +0.132] | Wilcoxon p = 3.06e-24 |
| S3A-c movie+word (Track C, word is a SOURCE) | 400 | exact_eig_optimal | -0.213 [-0.243, -0.183] | Wilcoxon p = 1.25e-32 |
| S3A-c movie+word (Track C, word is a SOURCE) | 400 | isolated_by_3 | +0.147 [+0.113, +0.182] | McNemar exact p = 3.47e-18 (59 cond only / 0 base only) |
| S3A-c movie+word (Track C, word is a SOURCE) | 400 | attempt_in_exact_set | +0.807 [+0.778, +0.835] | Wilcoxon p = 1.85e-63 |
| S3A-c movie+word (Track C, word is a SOURCE) | 400 | valid_rate | +0.126 [+0.106, +0.147] | Wilcoxon p = 2.17e-31 |
| S3A-c movie+word (Track C, word is a SOURCE) | 400 | repeat_rate | -0.419 [-0.449, -0.390] | Wilcoxon p = 8.45e-52 |
| S3C-c circuit+word (Track C, word is a SOURCE) | 400 | mean_attempts | -26.065 [-27.773, -24.343] | Wilcoxon p = 7.93e-59 |
| S3C-c circuit+word (Track C, word is a SOURCE) | 400 | success_at_3 | +0.718 [+0.667, +0.765] | McNemar exact p = 2.08e-77 (294 cond only / 7 base only) |
| S3C-c circuit+word (Track C, word is a SOURCE) | 400 | exact_eig_regret | +0.063 [+0.047, +0.079] | Wilcoxon p = 2.40e-17 |
| S3C-c circuit+word (Track C, word is a SOURCE) | 400 | exact_eig_optimal | -0.178 [-0.209, -0.148] | Wilcoxon p = 1.38e-25 |
| S3C-c circuit+word (Track C, word is a SOURCE) | 400 | isolated_by_3 | +0.070 [+0.030, +0.110] | McNemar exact p = 1.09e-03 (49 cond only / 21 base only) |
| S3C-c circuit+word (Track C, word is a SOURCE) | 400 | attempt_in_exact_set | +0.756 [+0.720, +0.792] | Wilcoxon p = 7.07e-62 |
| S3C-c circuit+word (Track C, word is a SOURCE) | 400 | valid_rate | +0.086 [+0.064, +0.108] | Wilcoxon p = 7.89e-15 |
| S3C-c circuit+word (Track C, word is a SOURCE) | 400 | repeat_rate | -0.402 [-0.434, -0.369] | Wilcoxon p = 7.07e-47 |
| Stage-2 in-domain ELBO+EIG v2 | 400 | mean_attempts | -27.175 [-28.695, -25.620] | Wilcoxon p = 3.19e-63 |
| Stage-2 in-domain ELBO+EIG v2 | 400 | success_at_3 | +0.825 [+0.785, +0.863] | McNemar exact p = 3.20e-96 (332 cond only / 2 base only) |
| Stage-2 in-domain ELBO+EIG v2 | 400 | exact_eig_regret | +0.062 [+0.046, +0.079] | Wilcoxon p = 8.90e-18 |
| Stage-2 in-domain ELBO+EIG v2 | 400 | exact_eig_optimal | -0.161 [-0.191, -0.131] | Wilcoxon p = 1.09e-22 |
| Stage-2 in-domain ELBO+EIG v2 | 400 | isolated_by_3 | +0.142 [+0.107, +0.180] | McNemar exact p = 1.64e-15 (59 cond only / 2 base only) |
| Stage-2 in-domain ELBO+EIG v2 | 400 | attempt_in_exact_set | +0.772 [+0.742, +0.802] | Wilcoxon p = 1.46e-63 |
| Stage-2 in-domain ELBO+EIG v2 | 400 | valid_rate | +0.129 [+0.109, +0.150] | Wilcoxon p = 2.62e-33 |
| Stage-2 in-domain ELBO+EIG v2 | 400 | repeat_rate | -0.407 [-0.438, -0.375] | Wilcoxon p = 2.93e-48 |
| Stage-2 in-domain ELBO+Random v2 anchor | 400 | mean_attempts | -27.400 [-28.868, -25.942] | Wilcoxon p = 7.70e-64 |
| Stage-2 in-domain ELBO+Random v2 anchor | 400 | success_at_3 | +0.620 [+0.568, +0.670] | McNemar exact p = 3.66e-65 (256 cond only / 8 base only) |
| Stage-2 in-domain ELBO+Random v2 anchor | 400 | exact_eig_regret | +0.198 [+0.179, +0.218] | Wilcoxon p = 2.39e-51 |
| Stage-2 in-domain ELBO+Random v2 anchor | 400 | exact_eig_optimal | -0.286 [-0.311, -0.261] | Wilcoxon p = 7.24e-48 |
| Stage-2 in-domain ELBO+Random v2 anchor | 400 | isolated_by_3 | +0.040 [-0.005, +0.085] | McNemar exact p = 9.70e-02 (49 cond only / 33 base only) |
| Stage-2 in-domain ELBO+Random v2 anchor | 400 | attempt_in_exact_set | +0.551 [+0.517, +0.584] | Wilcoxon p = 3.10e-59 |
| Stage-2 in-domain ELBO+Random v2 anchor | 400 | valid_rate | +0.131 [+0.111, +0.152] | Wilcoxon p = 1.80e-34 |
| Stage-2 in-domain ELBO+Random v2 anchor | 400 | repeat_rate | -0.424 [-0.452, -0.395] | Wilcoxon p = 4.07e-52 |
| Stage-2 in-domain ELBO+EIG action-only (v1) | 400 | mean_attempts | -11.393 [-13.225, -9.610] | Wilcoxon p = 7.75e-24 |
| Stage-2 in-domain ELBO+EIG action-only (v1) | 400 | success_at_3 | +0.050 [+0.007, +0.092] | McNemar exact p = 2.65e-02 (47 cond only / 27 base only) |
| Stage-2 in-domain ELBO+EIG action-only (v1) | 400 | exact_eig_regret | -0.008 [-0.025, +0.008] | Wilcoxon p = 9.33e-01 |
| Stage-2 in-domain ELBO+EIG action-only (v1) | 400 | exact_eig_optimal | +0.006 [-0.020, +0.033] | Wilcoxon p = 5.12e-01 |
| Stage-2 in-domain ELBO+EIG action-only (v1) | 400 | isolated_by_3 | +0.107 [+0.070, +0.147] | McNemar exact p = 6.03e-08 (54 cond only / 11 base only) |
| Stage-2 in-domain ELBO+EIG action-only (v1) | 400 | attempt_in_exact_set | +0.124 [+0.090, +0.158] | Wilcoxon p = 2.38e-12 |
| Stage-2 in-domain ELBO+EIG action-only (v1) | 400 | valid_rate | +0.106 [+0.085, +0.127] | Wilcoxon p = 9.90e-20 |
| Stage-2 in-domain ELBO+EIG action-only (v1) | 400 | repeat_rate | -0.155 [-0.192, -0.118] | Wilcoxon p = 1.32e-12 |
| Base (Track N: s3, frozen prompt) | 400 | mean_attempts | +0.700 [-0.593, +2.013] | Wilcoxon p = 3.87e-01 |
| Base (Track N: s3, frozen prompt) | 400 | success_at_3 | -0.030 [-0.058, -0.003] | McNemar exact p = 5.01e-02 (10 cond only / 22 base only) |
| Base (Track N: s3, frozen prompt) | 400 | exact_eig_regret | +0.078 [+0.061, +0.095] | Wilcoxon p = 4.52e-19 |
| Base (Track N: s3, frozen prompt) | 400 | exact_eig_optimal | -0.124 [-0.155, -0.092] | Wilcoxon p = 9.61e-12 |
| Base (Track N: s3, frozen prompt) | 400 | isolated_by_3 | -0.052 [-0.092, -0.013] | McNemar exact p = 1.25e-02 (22 cond only / 43 base only) |
| Base (Track N: s3, frozen prompt) | 400 | attempt_in_exact_set | -0.025 [-0.048, -0.002] | Wilcoxon p = 7.83e-01 |
| Base (Track N: s3, frozen prompt) | 400 | valid_rate | -0.020 [-0.048, +0.007] | Wilcoxon p = 2.75e-02 |
| Base (Track N: s3, frozen prompt) | 400 | repeat_rate | +0.032 [+0.002, +0.062] | Wilcoxon p = 9.83e-02 |
| P0 circuit student (s3) | 400 | mean_attempts | -3.478 [-5.013, -1.950] | Wilcoxon p = 8.28e-06 |
| P0 circuit student (s3) | 400 | success_at_3 | -0.033 [-0.065, -0.003] | McNemar exact p = 6.60e-02 (15 cond only / 28 base only) |
| P0 circuit student (s3) | 400 | exact_eig_regret | +0.021 [+0.002, +0.039] | Wilcoxon p = 2.10e-03 |
| P0 circuit student (s3) | 400 | exact_eig_optimal | +0.028 [+0.002, +0.055] | Wilcoxon p = 6.94e-03 |
| P0 circuit student (s3) | 400 | isolated_by_3 | -0.050 [-0.098, -0.003] | McNemar exact p = 5.44e-02 (39 cond only / 59 base only) |
| P0 circuit student (s3) | 400 | attempt_in_exact_set | +0.004 [-0.022, +0.029] | Wilcoxon p = 3.57e-04 |
| P0 circuit student (s3) | 400 | valid_rate | -0.018 [-0.048, +0.012] | Wilcoxon p = 1.96e-01 |
| P0 circuit student (s3) | 400 | repeat_rate | -0.222 [-0.257, -0.187] | Wilcoxon p = 1.09e-26 |
| P0 movie student (s3) | 400 | mean_attempts | +2.820 [+1.327, +4.310] | Wilcoxon p = 3.74e-04 |
| P0 movie student (s3) | 400 | success_at_3 | -0.010 [-0.043, +0.022] | McNemar exact p = 6.44e-01 (19 cond only / 23 base only) |
| P0 movie student (s3) | 400 | exact_eig_regret | +0.029 [+0.013, +0.044] | Wilcoxon p = 3.73e-08 |
| P0 movie student (s3) | 400 | exact_eig_optimal | -0.037 [-0.062, -0.012] | Wilcoxon p = 2.45e-04 |
| P0 movie student (s3) | 400 | isolated_by_3 | +0.092 [+0.055, +0.130] | McNemar exact p = 1.97e-06 (49 cond only / 12 base only) |
| P0 movie student (s3) | 400 | attempt_in_exact_set | -0.039 [-0.065, -0.013] | Wilcoxon p = 1.65e-07 |
| P0 movie student (s3) | 400 | valid_rate | +0.131 [+0.111, +0.151] | Wilcoxon p = 1.39e-34 |
| P0 movie student (s3) | 400 | repeat_rate | +0.245 [+0.212, +0.280] | Wilcoxon p = 1.30e-35 |
