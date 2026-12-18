# Exact Bayes+EIG teacher: random vs lowest-index tie-breaking (frozen synthetic episodes)

## train (3397 episodes)

| Teacher | Success@18 | EIG-optimal rate | Mean regret (bits) | Identified within 18 | Mean turns to identification | Bit acc@18 | Turns with >1 optimal query | Mean tie-set size (all / tied turns) | Lowest-index rule respected |
|---|---|---|---|---|---|---|---|---|---|
| old (random tie-break) | 1.000 | 1.000 | 3.95e-16 | 1.000 | 11.95 | 1.000 | 0.908 | 5.82 / 6.31 | 0.000 |
| new (lowest-index tie-break) | 1.000 | 1.000 | 1.75e-16 | 1.000 | 11.95 | 1.000 | 0.919 | 5.89 / 6.32 | 1.000 |

Queries that differ between old and new traces (position-wise, 18 turns): 0.917; episodes with identical query sequences: 0.000; mean first divergence turn: 0.31733882837798055; final guesses equal: 1.000.
Tie-set size by turn (old teacher): [11.07, 3.5, 2.88, 3.29, 2.76, 2.85, 3.24, 3.3, 3.86, 4.4, 5.07, 6.72, 8.81, 9.68, 9.53, 8.85, 8.0, 7.0]
Queries differing by turn: [0.819, 0.875, 0.875, 0.897, 0.905, 0.906, 0.918, 0.921, 0.923, 0.928, 0.914, 0.939, 0.943, 0.944, 0.948, 0.957, 0.947, 0.942]

## val (435 episodes)

| Teacher | Success@18 | EIG-optimal rate | Mean regret (bits) | Identified within 18 | Mean turns to identification | Bit acc@18 | Turns with >1 optimal query | Mean tie-set size (all / tied turns) | Lowest-index rule respected |
|---|---|---|---|---|---|---|---|---|---|
| old (random tie-break) | 1.000 | 1.000 | 3.88e-16 | 1.000 | 12.14 | 1.000 | 0.908 | 5.70 / 6.18 | 0.000 |
| new (lowest-index tie-break) | 1.000 | 1.000 | 1.78e-16 | 1.000 | 11.83 | 1.000 | 0.928 | 5.92 / 6.30 | 1.000 |

Queries that differ between old and new traces (position-wise, 18 turns): 0.925; episodes with identical query sequences: 0.000; mean first divergence turn: 0.2574712643678161; final guesses equal: 1.000.
Tie-set size by turn (old teacher): [11.0, 3.53, 2.86, 3.3, 2.79, 2.72, 3.01, 3.16, 3.51, 4.04, 4.68, 6.75, 8.45, 9.59, 9.43, 8.86, 8.0, 7.0]
Queries differing by turn: [0.818, 0.913, 0.929, 0.871, 0.933, 0.929, 0.926, 0.938, 0.943, 0.913, 0.91, 0.936, 0.952, 0.954, 0.956, 0.949, 0.945, 0.94]

