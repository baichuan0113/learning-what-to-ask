# TRACK C movie SOURCE checks, official rows 0-399 (Slurm 531723 COMPLETE): S3A-c / S3B-c under the canonical v2 prompt vs the Stage-2 in-domain v2 student on the same rows

Rows 0–399; per-episode means; paired statistics vs the base on the rows both conditions have.

| Condition | rows | success_at_10 | norm_rank | ref_eig_regret | ref_eig_optimal_rate | ref_p_best_at_10 | valid_rate | repeat_rate | foreign_rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (Track C: c protocol, canonical v2 prompt) | 400 / 400 | 0.028 | 0.742 | 0.212 | 0.000 | 0.245 | 0.998 | 0.012 | n/a |
| S3A-c movie+word (Track C, movie is a SOURCE) | 400 / 400 | 0.307 | 0.097 | 0.168 | 0.101 | 0.236 | 1.000 | 0.341 | n/a |
| S3B-c movie+circuit (Track C, movie is a SOURCE) | 400 / 400 | 0.292 | 0.111 | 0.174 | 0.079 | 0.240 | 1.000 | 0.326 | n/a |
| Stage-2 in-domain ELBO+EIG v2 (v2 prompt) | 400 / 400 | 0.330 | 0.086 | 0.148 | 0.087 | 0.252 | 1.000 | 0.261 | n/a |
| Stage-2 in-domain ELBO+Random v2 anchor | 400 / 400 | 0.168 | 0.201 | 0.408 | 0.000 | 0.111 | 1.000 | 0.799 | n/a |
| Base (Track N: s3, frozen v1 prompt) | 400 / 400 | 0.028 | 0.471 | 0.556 | 0.000 | 0.072 | 0.000 | 0.000 | 0.000 |

## Paired vs the base (same rows)

| Condition | paired rows | metric | diff (cond − base) [95 % CI] | test |
|---|---:|---|---|---|
| S3A-c movie+word (Track C, movie is a SOURCE) | 400 | success_at_10 | +0.280 [+0.233, +0.328] | McNemar exact p = 3.49e-26 (121 cond only / 9 base only) |
| S3A-c movie+word (Track C, movie is a SOURCE) | 400 | norm_rank | -0.645 [-0.680, -0.609] | Wilcoxon p = 2.74e-63 |
| S3A-c movie+word (Track C, movie is a SOURCE) | 400 | ref_eig_regret | -0.043 [-0.049, -0.038] | Wilcoxon p = 3.31e-36 |
| S3A-c movie+word (Track C, movie is a SOURCE) | 400 | ref_eig_optimal_rate | +0.101 [+0.091, +0.110] | Wilcoxon p = 4.47e-48 |
| S3A-c movie+word (Track C, movie is a SOURCE) | 400 | ref_p_best_at_10 | -0.009 [-0.028, +0.009] | Wilcoxon p = 2.08e-01 |
| S3A-c movie+word (Track C, movie is a SOURCE) | 400 | valid_rate | +0.002 [+0.000, +0.005] | Wilcoxon p = n/a |
| S3A-c movie+word (Track C, movie is a SOURCE) | 400 | repeat_rate | +0.330 [+0.314, +0.345] | Wilcoxon p = 4.28e-66 |
| S3B-c movie+circuit (Track C, movie is a SOURCE) | 400 | success_at_10 | +0.265 [+0.215, +0.315] | McNemar exact p = 4.95e-24 (116 cond only / 10 base only) |
| S3B-c movie+circuit (Track C, movie is a SOURCE) | 400 | norm_rank | -0.631 [-0.667, -0.594] | Wilcoxon p = 1.20e-61 |
| S3B-c movie+circuit (Track C, movie is a SOURCE) | 400 | ref_eig_regret | -0.038 [-0.043, -0.032] | Wilcoxon p = 1.38e-28 |
| S3B-c movie+circuit (Track C, movie is a SOURCE) | 400 | ref_eig_optimal_rate | +0.079 [+0.072, +0.085] | Wilcoxon p = 7.41e-51 |
| S3B-c movie+circuit (Track C, movie is a SOURCE) | 400 | ref_p_best_at_10 | -0.006 [-0.025, +0.014] | Wilcoxon p = 4.70e-01 |
| S3B-c movie+circuit (Track C, movie is a SOURCE) | 400 | valid_rate | +0.002 [+0.000, +0.005] | Wilcoxon p = n/a |
| S3B-c movie+circuit (Track C, movie is a SOURCE) | 400 | repeat_rate | +0.314 [+0.299, +0.330] | Wilcoxon p = 6.12e-65 |
| Stage-2 in-domain ELBO+EIG v2 (v2 prompt) | 400 | success_at_10 | +0.302 [+0.253, +0.352] | McNemar exact p = 4.79e-28 (131 cond only / 10 base only) |
| Stage-2 in-domain ELBO+EIG v2 (v2 prompt) | 400 | norm_rank | -0.657 [-0.691, -0.622] | Wilcoxon p = 2.40e-64 |
| Stage-2 in-domain ELBO+EIG v2 (v2 prompt) | 400 | ref_eig_regret | -0.064 [-0.069, -0.058] | Wilcoxon p = 2.30e-54 |
| Stage-2 in-domain ELBO+EIG v2 (v2 prompt) | 400 | ref_eig_optimal_rate | +0.087 [+0.079, +0.094] | Wilcoxon p = 9.37e-52 |
| Stage-2 in-domain ELBO+EIG v2 (v2 prompt) | 400 | ref_p_best_at_10 | +0.007 [-0.012, +0.026] | Wilcoxon p = 7.41e-01 |
| Stage-2 in-domain ELBO+EIG v2 (v2 prompt) | 400 | valid_rate | +0.002 [+0.000, +0.005] | Wilcoxon p = n/a |
| Stage-2 in-domain ELBO+EIG v2 (v2 prompt) | 400 | repeat_rate | +0.249 [+0.235, +0.264] | Wilcoxon p = 8.36e-65 |
| Stage-2 in-domain ELBO+Random v2 anchor | 400 | success_at_10 | +0.140 [+0.100, +0.180] | McNemar exact p = 1.35e-11 (65 cond only / 9 base only) |
| Stage-2 in-domain ELBO+Random v2 anchor | 400 | norm_rank | -0.541 [-0.581, -0.502] | Wilcoxon p = 2.04e-56 |
| Stage-2 in-domain ELBO+Random v2 anchor | 400 | ref_eig_regret | +0.197 [+0.191, +0.203] | Wilcoxon p = 2.73e-67 |
| Stage-2 in-domain ELBO+Random v2 anchor | 400 | ref_eig_optimal_rate | -0.000 [-0.001, +0.000] | Wilcoxon p = n/a |
| Stage-2 in-domain ELBO+Random v2 anchor | 400 | ref_p_best_at_10 | -0.134 [-0.151, -0.119] | Wilcoxon p = 1.69e-44 |
| Stage-2 in-domain ELBO+Random v2 anchor | 400 | valid_rate | +0.002 [+0.000, +0.005] | Wilcoxon p = n/a |
| Stage-2 in-domain ELBO+Random v2 anchor | 400 | repeat_rate | +0.787 [+0.777, +0.797] | Wilcoxon p = 3.29e-69 |
| Base (Track N: s3, frozen v1 prompt) | 400 | success_at_10 | +0.000 [-0.022, +0.022] | McNemar exact p = 1.00e+00 (11 cond only / 11 base only) |
| Base (Track N: s3, frozen v1 prompt) | 400 | norm_rank | -0.271 [-0.313, -0.229] | Wilcoxon p = 8.24e-26 |
| Base (Track N: s3, frozen v1 prompt) | 400 | ref_eig_regret | +0.345 [+0.341, +0.349] | Wilcoxon p = 2.72e-67 |
| Base (Track N: s3, frozen v1 prompt) | 400 | ref_eig_optimal_rate | -0.000 [-0.001, +0.000] | Wilcoxon p = n/a |
| Base (Track N: s3, frozen v1 prompt) | 400 | ref_p_best_at_10 | -0.173 [-0.190, -0.157] | Wilcoxon p = 4.92e-58 |
| Base (Track N: s3, frozen v1 prompt) | 400 | valid_rate | -0.998 [-1.000, -0.995] | Wilcoxon p = 2.41e-88 |
| Base (Track N: s3, frozen v1 prompt) | 400 | repeat_rate | -0.012 [-0.017, -0.007] | Wilcoxon p = 8.65e-06 |
