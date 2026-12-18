# Circuit choice analysis: stage3b_circuit_pilot_rows100_joint

Generated 2026-09-17T22:24:29-0500 from `outputs/eval/circuit_pilot_rows100_joint/heldout_circuit/<condition>.jsonl` and `data/eval/circuit_official300/bank.jsonl` (rows < 100); contrast examples only.  'ones' = number of 1s in the queried input; 'input seen' = the input pattern was already queried on any circuit; 'circuit seen' = that circuit was already queried.  EIG-best = the reference-optimal candidate of the same set; random = mean over the 8 candidates.

## Chosen-candidate features and loss by history length

| Condition | bucket | n | norm regret ↓ | EIG rank of choice (0 = best) ↓ | ones (chosen / EIG-best / random) | input seen (chosen / EIG-best / random) | circuit seen (chosen / EIG-best / random) |
|---|---|---:|---:|---:|---|---|---|
| Base Llama-3.1-8B-Instruct | turn 0 | 400 | 0.519 | 4.52 | 1.89 / 0.30 / 1.53 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| Base Llama-3.1-8B-Instruct | history 1-5 | 400 | 0.431 | 3.94 | 1.77 / 1.04 / 1.60 | 0.36 / 0.48 / 0.35 | 0.88 / 0.66 / 0.78 |
| Base Llama-3.1-8B-Instruct | history > 5 | 462 | 0.623 | 3.84 | 1.91 / 1.47 / 1.62 | 0.76 / 0.75 / 0.73 | 1.00 / 1.00 / 1.00 |
| JOINT policy + Shuffled-EIG ranking (MW -> C; control) | turn 0 | 400 | 0.341 | 3.67 | 1.50 / 0.30 / 1.53 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| JOINT policy + Shuffled-EIG ranking (MW -> C; control) | history 1-5 | 400 | 0.332 | 3.66 | 1.64 / 1.04 / 1.60 | 0.36 / 0.48 / 0.35 | 0.77 / 0.66 / 0.78 |
| JOINT policy + Shuffled-EIG ranking (MW -> C; control) | history > 5 | 462 | 0.549 | 4.19 | 1.59 / 1.47 / 1.62 | 0.74 / 0.75 / 0.73 | 1.00 / 1.00 / 1.00 |
| JOINT policy + Hard-EIG ranking (MW -> C) | turn 0 | 400 | 0.394 | 4.01 | 1.62 / 0.30 / 1.53 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| JOINT policy + Hard-EIG ranking (MW -> C) | history 1-5 | 400 | 0.336 | 3.61 | 1.50 / 1.04 / 1.60 | 0.36 / 0.48 / 0.35 | 0.76 / 0.66 / 0.78 |
| JOINT policy + Hard-EIG ranking (MW -> C) | history > 5 | 462 | 0.549 | 4.37 | 1.67 / 1.47 / 1.62 | 0.72 / 0.75 / 0.73 | 1.00 / 1.00 / 1.00 |
| JOINT policy + Soft-EIG ranking (MW -> C; primary) | turn 0 | 400 | 0.882 | 6.07 | 2.57 / 0.30 / 1.53 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| JOINT policy + Soft-EIG ranking (MW -> C; primary) | history 1-5 | 400 | 0.424 | 4.00 | 2.06 / 1.04 / 1.60 | 0.13 / 0.48 / 0.35 | 0.76 / 0.66 / 0.78 |
| JOINT policy + Soft-EIG ranking (MW -> C; primary) | history > 5 | 462 | 0.560 | 2.92 | 1.92 / 1.47 / 1.62 | 0.66 / 0.75 / 0.73 | 1.00 / 1.00 / 1.00 |
| Track C S3A-c student (policy only, no ranking loss) | turn 0 | 400 | 0.477 | 3.79 | 1.79 / 0.30 / 1.53 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| Track C S3A-c student (policy only, no ranking loss) | history 1-5 | 400 | 0.484 | 4.07 | 1.90 / 1.04 / 1.60 | 0.30 / 0.48 / 0.35 | 0.83 / 0.66 / 0.78 |
| Track C S3A-c student (policy only, no ranking loss) | history > 5 | 462 | 0.610 | 3.05 | 1.95 / 1.47 / 1.62 | 0.68 / 0.75 / 0.73 | 1.00 / 1.00 / 1.00 |
| Stage-2 in-domain circuit ELBO+EIG student (ceiling reference) | turn 0 | 400 | 0.490 | 3.58 | 1.62 / 0.30 / 1.53 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| Stage-2 in-domain circuit ELBO+EIG student (ceiling reference) | history 1-5 | 400 | 0.386 | 3.59 | 1.69 / 1.04 / 1.60 | 0.28 / 0.48 / 0.35 | 0.83 / 0.66 / 0.78 |
| Stage-2 in-domain circuit ELBO+EIG student (ceiling reference) | history > 5 | 462 | 0.469 | 2.68 | 1.67 / 1.47 / 1.62 | 0.75 / 0.75 / 0.73 | 1.00 / 1.00 / 1.00 |

Turn-0 mean reference EIG (bits) by number of 1s in the queried input: 0 ones 0.989, 1 ones 0.985, 2 ones 0.837, 3 ones 0.616.
