# Circuit choice analysis: stage3b_circuit_joint_rows300

Generated 2026-09-17T23:53:29-0500 from `outputs/eval/circuit_joint_rows300/heldout_circuit/<condition>.jsonl` and `data/eval/circuit_official300/bank.jsonl` (rows < 300); contrast examples only.  'ones' = number of 1s in the queried input; 'input seen' = the input pattern was already queried on any circuit; 'circuit seen' = that circuit was already queried.  EIG-best = the reference-optimal candidate of the same set; random = mean over the 8 candidates.

## Chosen-candidate features and loss by history length

| Condition | bucket | n | norm regret ↓ | EIG rank of choice (0 = best) ↓ | ones (chosen / EIG-best / random) | input seen (chosen / EIG-best / random) | circuit seen (chosen / EIG-best / random) |
|---|---|---:|---:|---:|---|---|---|
| Base Llama-3.1-8B-Instruct | turn 0 | 1144 | 0.365 | 3.87 | 1.84 / 1.40 / 1.52 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| Base Llama-3.1-8B-Instruct | history 1-5 | 1182 | 0.408 | 3.57 | 1.79 / 1.34 / 1.53 | 0.42 / 0.42 / 0.37 | 0.87 / 0.77 / 0.78 |
| Base Llama-3.1-8B-Instruct | history > 5 | 1334 | 0.579 | 3.76 | 1.91 / 1.52 / 1.56 | 0.78 / 0.80 / 0.76 | 0.99 / 0.98 / 0.99 |
| JOINT policy + Shuffled-EIG ranking (MW_to_C; control) | turn 0 | 1144 | 0.299 | 3.81 | 1.52 / 1.40 / 1.52 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| JOINT policy + Shuffled-EIG ranking (MW_to_C; control) | history 1-5 | 1182 | 0.390 | 3.77 | 1.54 / 1.34 / 1.53 | 0.35 / 0.42 / 0.37 | 0.78 / 0.77 / 0.78 |
| JOINT policy + Shuffled-EIG ranking (MW_to_C; control) | history > 5 | 1334 | 0.546 | 4.05 | 1.52 / 1.52 / 1.56 | 0.75 / 0.80 / 0.76 | 0.99 / 0.98 / 0.99 |
| JOINT policy + Soft-EIG ranking (MW_to_C; primary) | turn 0 | 1144 | 0.592 | 4.36 | 2.47 / 1.40 / 1.52 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| JOINT policy + Soft-EIG ranking (MW_to_C; primary) | history 1-5 | 1182 | 0.398 | 3.44 | 1.75 / 1.34 / 1.53 | 0.21 / 0.42 / 0.37 | 0.77 / 0.77 / 0.78 |
| JOINT policy + Soft-EIG ranking (MW_to_C; primary) | history > 5 | 1334 | 0.536 | 2.97 | 1.87 / 1.52 / 1.56 | 0.70 / 0.80 / 0.76 | 0.98 / 0.98 / 0.99 |
| Track C S3A-c student (policy only) | turn 0 | 1144 | 0.384 | 3.37 | 1.82 / 1.40 / 1.52 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| Track C S3A-c student (policy only) | history 1-5 | 1182 | 0.472 | 3.74 | 1.88 / 1.34 / 1.53 | 0.34 / 0.42 / 0.37 | 0.82 / 0.77 / 0.78 |
| Track C S3A-c student (policy only) | history > 5 | 1334 | 0.623 | 3.35 | 1.97 / 1.52 / 1.56 | 0.73 / 0.80 / 0.76 | 0.99 / 0.98 / 0.99 |
| Stage-2 in-domain circuit ELBO+EIG student (ceiling reference) | turn 0 | 1144 | 0.253 | 2.56 | 1.76 / 1.40 / 1.52 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| Stage-2 in-domain circuit ELBO+EIG student (ceiling reference) | history 1-5 | 1182 | 0.316 | 3.01 | 1.69 / 1.34 / 1.53 | 0.35 / 0.42 / 0.37 | 0.80 / 0.77 / 0.78 |
| Stage-2 in-domain circuit ELBO+EIG student (ceiling reference) | history > 5 | 1334 | 0.427 | 2.69 | 1.72 / 1.52 / 1.56 | 0.78 / 0.80 / 0.76 | 0.98 / 0.98 / 0.99 |
| JOINT policy + Hard-EIG ranking (MW_to_C) | turn 0 | 1144 | 0.285 | 3.91 | 1.55 / 1.40 / 1.52 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| JOINT policy + Hard-EIG ranking (MW_to_C) | history 1-5 | 1182 | 0.376 | 3.67 | 1.50 / 1.34 / 1.53 | 0.37 / 0.42 / 0.37 | 0.78 / 0.77 / 0.78 |
| JOINT policy + Hard-EIG ranking (MW_to_C) | history > 5 | 1334 | 0.548 | 4.25 | 1.59 / 1.52 / 1.56 | 0.75 / 0.80 / 0.76 | 0.99 / 0.98 / 0.99 |

Turn-0 mean reference EIG (bits) by number of 1s in the queried input: 0 ones 0.519, 1 ones 0.873, 2 ones 0.826, 3 ones 0.407.
