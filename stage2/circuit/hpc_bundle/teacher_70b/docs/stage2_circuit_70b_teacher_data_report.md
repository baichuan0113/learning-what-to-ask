# 70B teacher data report — meta-llama/Llama-3.1-70B-Instruct

Generated 2026-09-11T03:39:36+00:00. QC status: **PASS**.

## Teacher condition

```text
teacher model/revision = meta-llama/Llama-3.1-70B-Instruct @ 1605565b47bb9346c5515c34102e054115b4f98b
precision              = torch.bfloat16 (BF16, unquantized)   tensor parallel = 4
GPUs                   = 4 x NVIDIA A100-SXM4-80GB   vLLM 0.11.0
decoding               = greedy (temperature 0, seed 0), query constraint = choice, final constraint = regex
episodes generated     = 3832 (72808 generations)
rollout wall time      = 0.19 h over Slurm jobs ['519559']
throughput             = 19725 episodes/hour, 0.2 s/episode (amortised)
model load             = 73 s
```

## Synthetic teacher quality (same frozen episodes as ELBO+EIG)

`Ident@12/@18` = exact posterior identified the hidden table after 12 / 18 queries (post-hoc proxy for Success@12; the LLM teacher emits a single final guess at 18).

| split | inventory | N | teacher | Success@18 | Bit Acc | Ident@12 | Ident@18 | EIG optimal | mean regret | median regret | sel. EIG |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | overall | 3397 | Llama-3.1-70B-Instruct | 0.002 | 0.686 | 0.034 | 0.449 | 0.300 | 0.340 | 0.221 | 0.556 |
| train | overall | 3397 | ELBO+EIG (reference) | 1.000 | 1.000 | 0.635 | 1.000 | 0.963 | 0.002 | 0.000 | 0.629 |
| train | 3/3/0 | 242 | Llama-3.1-70B-Instruct | 0.000 | 0.654 | 0.000 | 0.397 | 0.315 | 0.425 | 0.719 | 0.362 |
| train | 3/3/0 | 242 | ELBO+EIG (reference) | 1.000 | 1.000 | 0.934 | 1.000 | 1.000 | 0.000 | 0.000 | 0.393 |
| train | 3/3/1 | 1585 | Llama-3.1-70B-Instruct | 0.004 | 0.652 | 0.026 | 0.456 | 0.290 | 0.335 | 0.196 | 0.552 |
| train | 3/3/1 | 1585 | ELBO+EIG (reference) | 1.000 | 1.000 | 0.519 | 1.000 | 0.961 | 0.004 | 0.000 | 0.647 |
| train | 1/5/2 | 1570 | Llama-3.1-70B-Instruct | 0.000 | 0.726 | 0.048 | 0.449 | 0.309 | 0.333 | 0.227 | 0.590 |
| train | 1/5/2 | 1570 | ELBO+EIG (reference) | 1.000 | 1.000 | 0.706 | 1.000 | 0.959 | 0.001 | 0.000 | 0.647 |
| val | overall | 435 | Llama-3.1-70B-Instruct | 0.000 | 0.684 | 0.016 | 0.402 | 0.284 | 0.347 | 0.238 | 0.565 |
| val | overall | 435 | ELBO+EIG (reference) | 1.000 | 1.000 | 0.628 | 1.000 | 0.959 | 0.003 | 0.000 | 0.640 |
| val | 3/3/0 | 23 | Llama-3.1-70B-Instruct | 0.000 | 0.620 | 0.000 | 0.130 | 0.290 | 0.414 | 0.189 | 0.414 |
| val | 3/3/0 | 23 | ELBO+EIG (reference) | 1.000 | 1.000 | 0.913 | 1.000 | 1.000 | 0.000 | 0.000 | 0.432 |
| val | 3/3/1 | 209 | Llama-3.1-70B-Instruct | 0.000 | 0.662 | 0.019 | 0.545 | 0.288 | 0.341 | 0.205 | 0.550 |
| val | 3/3/1 | 209 | ELBO+EIG (reference) | 1.000 | 1.000 | 0.493 | 1.000 | 0.960 | 0.005 | 0.000 | 0.654 |
| val | 1/5/2 | 203 | Llama-3.1-70B-Instruct | 0.000 | 0.715 | 0.015 | 0.286 | 0.279 | 0.345 | 0.240 | 0.597 |
| val | 1/5/2 | 203 | ELBO+EIG (reference) | 1.000 | 1.000 | 0.734 | 1.000 | 0.953 | 0.001 | 0.000 | 0.649 |

## Format / protocol

```text
train: valid query rate 1.000, invalid 0.000, repeated 0.000, final parse 1.000, prompt tokens/turn 552, new tokens/turn 13.0
val: valid query rate 1.000, invalid 0.000, repeated 0.000, final parse 1.000, prompt tokens/turn 552, new tokens/turn 13.0
```

## Per-turn exact-EIG curves (t = 1..18, train split)

```text
70B  EIG-optimal rate: 0.46 0.09 0.28 0.14 0.14 0.10 0.29 0.22 0.11 0.30 0.22 0.34 0.38 0.32 0.40 0.46 0.54 0.63
70B  EIG regret:       0.21 0.43 0.25 0.38 0.44 0.50 0.30 0.26 0.30 0.27 0.29 0.30 0.34 0.45 0.36 0.38 0.33 0.30
ELBO EIG regret:       0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.01 0.01 0.01 0.00 0.01 0.00 0.00 0.00 0.00 0.00 0.00
```
