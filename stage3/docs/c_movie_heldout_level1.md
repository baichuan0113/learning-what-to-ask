# TRACK C HELD-OUT movie result, official rows 0-999 (Slurm 531722, COMPLETE; paired vs the Track C base; per-episode means)

Rows 0–999; per-episode means; paired statistics vs the base on the rows both conditions have.

| Condition | rows | success_at_10 | norm_rank | ref_eig_regret | ref_eig_optimal_rate | ref_p_best_at_10 | valid_rate | repeat_rate | foreign_rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (Track C: c protocol, canonical v1 prompt) | 1000 / 1000 | 0.022 | 0.595 | 0.248 | 0.002 | 0.227 | 0.906 | 0.023 | n/a |
| S3C-c circuit+word student (Track C, HELD-OUT) | 1000 / 1000 | 0.028 | 0.518 | 0.240 | 0.002 | 0.229 | 0.983 | 0.062 | n/a |
| Stage-2 in-domain ELBO+EIG v2 (v2 prompt) | 1000 / 1000 | 0.345 | 0.100 | 0.162 | 0.066 | 0.247 | 1.000 | 0.301 | n/a |
| Stage-2 in-domain ELBO+Random v2 anchor (v2 prompt) | 1000 / 1000 | 0.176 | 0.208 | 0.399 | 0.000 | 0.118 | 1.000 | 0.798 | n/a |
| Base (Track N: s3, frozen v1 prompt; rows 0-399) | 400 / 1000 | 0.028 | 0.471 | 0.556 | 0.000 | 0.072 | 0.000 | 0.000 | 0.000 |
| P0 circuit student (s3; rows 0-399) | 400 / 1000 | 0.040 | 0.473 | 0.253 | 0.000 | 0.209 | 0.946 | 0.063 | 0.000 |
| P0 word student (s3; rows 0-399) | 400 / 1000 | 0.050 | 0.457 | 0.446 | 0.000 | 0.112 | 0.289 | 0.005 | 0.480 |

## Paired vs the base (same rows)

| Condition | paired rows | metric | diff (cond − base) [95 % CI] | test |
|---|---:|---|---|---|
| S3C-c circuit+word student (Track C, HELD-OUT) | 1000 | success_at_10 | +0.006 [-0.006, +0.018] | McNemar exact p = 4.18e-01 (22 cond only / 16 base only) |
| S3C-c circuit+word student (Track C, HELD-OUT) | 1000 | norm_rank | -0.078 [-0.102, -0.054] | Wilcoxon p = 2.89e-10 |
| S3C-c circuit+word student (Track C, HELD-OUT) | 1000 | ref_eig_regret | -0.008 [-0.013, -0.004] | Wilcoxon p = 1.06e-03 |
| S3C-c circuit+word student (Track C, HELD-OUT) | 1000 | ref_eig_optimal_rate | -0.000 [-0.001, +0.001] | Wilcoxon p = 1.00e+00 |
| S3C-c circuit+word student (Track C, HELD-OUT) | 1000 | ref_p_best_at_10 | +0.002 [-0.007, +0.012] | Wilcoxon p = 7.29e-01 |
| S3C-c circuit+word student (Track C, HELD-OUT) | 1000 | valid_rate | +0.077 [+0.068, +0.086] | Wilcoxon p = 2.17e-55 |
| S3C-c circuit+word student (Track C, HELD-OUT) | 1000 | repeat_rate | +0.039 [+0.033, +0.045] | Wilcoxon p = 1.43e-30 |
| Stage-2 in-domain ELBO+EIG v2 (v2 prompt) | 1000 | success_at_10 | +0.323 [+0.292, +0.355] | McNemar exact p = 6.17e-80 (339 cond only / 16 base only) |
| Stage-2 in-domain ELBO+EIG v2 (v2 prompt) | 1000 | norm_rank | -0.496 [-0.518, -0.472] | Wilcoxon p = 9.59e-146 |
| Stage-2 in-domain ELBO+EIG v2 (v2 prompt) | 1000 | ref_eig_regret | -0.086 [-0.091, -0.082] | Wilcoxon p = 8.54e-130 |
| Stage-2 in-domain ELBO+EIG v2 (v2 prompt) | 1000 | ref_eig_optimal_rate | +0.063 [+0.059, +0.068] | Wilcoxon p = 8.07e-98 |
| Stage-2 in-domain ELBO+EIG v2 (v2 prompt) | 1000 | ref_p_best_at_10 | +0.021 [+0.009, +0.032] | Wilcoxon p = 1.69e-03 |
| Stage-2 in-domain ELBO+EIG v2 (v2 prompt) | 1000 | valid_rate | +0.093 [+0.086, +0.102] | Wilcoxon p = 3.65e-91 |
| Stage-2 in-domain ELBO+EIG v2 (v2 prompt) | 1000 | repeat_rate | +0.278 [+0.268, +0.288] | Wilcoxon p = 4.28e-155 |
| Stage-2 in-domain ELBO+Random v2 anchor (v2 prompt) | 1000 | success_at_10 | +0.154 [+0.128, +0.179] | McNemar exact p = 2.00e-31 (175 cond only / 21 base only) |
| Stage-2 in-domain ELBO+Random v2 anchor (v2 prompt) | 1000 | norm_rank | -0.387 [-0.411, -0.362] | Wilcoxon p = 2.70e-112 |
| Stage-2 in-domain ELBO+Random v2 anchor (v2 prompt) | 1000 | ref_eig_regret | +0.152 [+0.148, +0.156] | Wilcoxon p = 3.45e-164 |
| Stage-2 in-domain ELBO+Random v2 anchor (v2 prompt) | 1000 | ref_eig_optimal_rate | -0.002 [-0.003, -0.001] | Wilcoxon p = 2.73e-06 |
| Stage-2 in-domain ELBO+Random v2 anchor (v2 prompt) | 1000 | ref_p_best_at_10 | -0.109 [-0.119, -0.099] | Wilcoxon p = 1.80e-86 |
| Stage-2 in-domain ELBO+Random v2 anchor (v2 prompt) | 1000 | valid_rate | +0.094 [+0.086, +0.102] | Wilcoxon p = 2.15e-91 |
| Stage-2 in-domain ELBO+Random v2 anchor (v2 prompt) | 1000 | repeat_rate | +0.775 [+0.768, +0.781] | Wilcoxon p = 6.01e-168 |
| Base (Track N: s3, frozen v1 prompt; rows 0-399) | 400 | success_at_10 | -0.003 [-0.020, +0.015] | McNemar exact p = 1.00e+00 (6 cond only / 7 base only) |
| Base (Track N: s3, frozen v1 prompt; rows 0-399) | 400 | norm_rank | -0.147 [-0.182, -0.113] | Wilcoxon p = 1.42e-14 |
| Base (Track N: s3, frozen v1 prompt; rows 0-399) | 400 | ref_eig_regret | +0.300 [+0.294, +0.307] | Wilcoxon p = 2.72e-67 |
| Base (Track N: s3, frozen v1 prompt; rows 0-399) | 400 | ref_eig_optimal_rate | -0.005 [-0.007, -0.003] | Wilcoxon p = 1.31e-05 |
| Base (Track N: s3, frozen v1 prompt; rows 0-399) | 400 | ref_p_best_at_10 | -0.143 [-0.158, -0.128] | Wilcoxon p = 1.59e-55 |
| Base (Track N: s3, frozen v1 prompt; rows 0-399) | 400 | valid_rate | -0.899 [-0.912, -0.885] | Wilcoxon p = 1.11e-69 |
| Base (Track N: s3, frozen v1 prompt; rows 0-399) | 400 | repeat_rate | -0.027 [-0.032, -0.022] | Wilcoxon p = 6.68e-21 |
| P0 circuit student (s3; rows 0-399) | 400 | success_at_10 | +0.010 [+0.000, +0.022] | McNemar exact p = 2.19e-01 (5 cond only / 1 base only) |
| P0 circuit student (s3; rows 0-399) | 400 | norm_rank | -0.145 [-0.179, -0.111] | Wilcoxon p = 5.79e-15 |
| P0 circuit student (s3; rows 0-399) | 400 | ref_eig_regret | -0.004 [-0.012, +0.005] | Wilcoxon p = 3.54e-01 |
| P0 circuit student (s3; rows 0-399) | 400 | ref_eig_optimal_rate | -0.005 [-0.007, -0.003] | Wilcoxon p = 5.70e-05 |
| P0 circuit student (s3; rows 0-399) | 400 | ref_p_best_at_10 | -0.005 [-0.022, +0.011] | Wilcoxon p = 4.85e-01 |
| P0 circuit student (s3; rows 0-399) | 400 | valid_rate | +0.047 [+0.028, +0.068] | Wilcoxon p = 4.67e-07 |
| P0 circuit student (s3; rows 0-399) | 400 | repeat_rate | +0.036 [+0.026, +0.047] | Wilcoxon p = 3.47e-10 |
| P0 word student (s3; rows 0-399) | 400 | success_at_10 | +0.020 [+0.005, +0.035] | McNemar exact p = 2.15e-02 (9 cond only / 1 base only) |
| P0 word student (s3; rows 0-399) | 400 | norm_rank | -0.161 [-0.195, -0.128] | Wilcoxon p = 1.04e-17 |
| P0 word student (s3; rows 0-399) | 400 | ref_eig_regret | +0.190 [+0.181, +0.199] | Wilcoxon p = 2.78e-67 |
| P0 word student (s3; rows 0-399) | 400 | ref_eig_optimal_rate | -0.005 [-0.007, -0.003] | Wilcoxon p = 1.31e-05 |
| P0 word student (s3; rows 0-399) | 400 | ref_p_best_at_10 | -0.103 [-0.118, -0.088] | Wilcoxon p = 2.84e-35 |
| P0 word student (s3; rows 0-399) | 400 | valid_rate | -0.610 [-0.633, -0.585] | Wilcoxon p = 2.95e-67 |
| P0 word student (s3; rows 0-399) | 400 | repeat_rate | -0.022 [-0.028, -0.016] | Wilcoxon p = 2.30e-13 |
