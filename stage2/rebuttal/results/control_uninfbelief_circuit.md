# Circuit control: token-matched uninformative belief line (Exact-Bayes+EIG teacher, Llama-3.1-8B seed 0, official 300 rows)

| Condition | Success@18 [Wilson 95%] | Bit acc | EIG-optimal queries | Failures (after / before collapse) | Final belief MAE vs exact | Guess = belief |
|---|---|---|---|---|---|---|
| Base Llama-3.1-8B | 0.000 [0.000, 0.013] | 0.380 | 0.264 | 300 (99 / 201) | n/a | n/a |
| A: action-only | 0.643 [0.588, 0.695] | 0.974 | 0.896 | 107 (89 / 18) | n/a | n/a |
| C: uninformative belief line (control) | 0.717 [0.663, 0.765] | 0.980 | 0.864 | 85 (64 / 21) | 0.496 | 1.000 |
| B: belief scratchpad | 0.840 [0.794, 0.877] | 0.989 | 0.959 | 48 (40 / 8) | 0.011 | 1.000 |

| Paired contrast (identical episodes) | diff [paired bootstrap 95%] | discordant (b only / a only) | exact McNemar p |
|---|---|---|---|
| C vs A (control − action-only) | +0.073 [+0.010, +0.137] | 58 / 36 | 0.0298 |
| B vs C (scratchpad − control) | +0.123 [+0.060, +0.187] | 67 / 30 | 0.000219 |
| B vs A (scratchpad − action-only) | +0.197 [+0.133, +0.257] | 82 / 23 | 5.96e-09 |
| C vs base | +0.717 [+0.667, +0.767] | 215 / 0 | 3.8e-65 |

Control belief lines equal to the constant 0.50 line: 1.000 of turns; belief MAE vs the exact posterior over all turns: control 0.398, scratchpad 0.008.
