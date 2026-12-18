# Circuit action-only students: Exact Bayes+EIG with lowest-index tie-breaking vs the paper's students (official 300 rows)

| Student | Success@18 [Wilson 95%] | Bit acc | EIG-optimal | Mean EIG regret (bits) | Identified@18 | Failures (after / before collapse) | Invalid / repeat turn rate |
|---|---|---|---|---|---|---|---|
| Base Llama-3.1-8B | 0.000 [0.000, 0.013] | 0.380 | 0.264 | 0.317 | 0.330 | 300 (99 / 201) | 0.091 / 0.000 |
| Exact Bayes+EIG, random tie-break (paper) | 0.643 [0.588, 0.695] | 0.974 | 0.896 | 0.066 | 0.897 | 107 (89 / 18) | 0.000 / 0.000 |
| Exact Bayes+EIG, lowest-index tie-break (new) | 0.873 [0.831, 0.906] | 0.990 | 0.976 | 0.020 | 0.967 | 38 (30 / 8) | 0.000 / 0.000 |
| ELBO+EIG (paper) | 0.920 [0.884, 0.946] | 0.996 | 0.954 | 0.014 | 0.997 | 24 (23 / 1) | 0.000 / 0.000 |

| Success@18 per gate inventory (AND/OR/NOT) | 1/5/2 | 3/3/0 | 3/3/1 |
|---|---|---|---|
| Exact Bayes+EIG, random tie-break (paper) | 0.560 (n=100) | 0.850 (n=100) | 0.520 (n=100) |
| Exact Bayes+EIG, lowest-index tie-break (new) | 0.900 (n=100) | 0.920 (n=100) | 0.800 (n=100) |
| ELBO+EIG (paper) | 0.920 (n=100) | 1.000 (n=100) | 0.840 (n=100) |

| Paired contrast (identical episodes) | diff [paired bootstrap 95%] | discordant (new only / other only) | exact McNemar p |
|---|---|---|---|
| new vs Exact Bayes+EIG random tie-break (paper) | +0.230 [+0.163, +0.293] | 94 / 25 | 1.34e-10 |
| new vs ELBO+EIG (paper) | -0.047 [-0.093, +0.000] | 19 / 33 | 0.0704 |
| new vs base | +0.873 [+0.833, +0.910] | 262 / 0 | 2.7e-79 |

Validation loss per epoch: random tie-break (paper) [0.1463, 0.1305, 0.1239, 0.1239]; lowest-index tie-break (new) [0.021, 0.0074, 0.0062, 0.0062].
