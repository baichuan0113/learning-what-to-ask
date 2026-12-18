# 70B teacher data report — meta-llama/Llama-3.1-70B-Instruct (Movie Recommendation)

Generated 2026-09-13T06:23:01+00:00. QC status: **PASS**.

## Teacher condition

```text
teacher model/revision = meta-llama/Llama-3.1-70B-Instruct @ 1605565b47bb9346c5515c34102e054115b4f98b
precision              = torch.bfloat16 (BF16, unquantized)   tensor parallel = 4   max_num_seqs = 128   prefix caching = True
GPUs                   = 4 x NVIDIA A100-SXM4-80GB   vLLM 0.11.0
decoding               = greedy (temperature 0, seed 0), question constraint = choice (not-yet-asked ordered pairs as full sentences), final constraint = choice (40 unseen titles), engine = trie_logits_processor
episodes generated     = 4400 (48400 generations; 162613173 prompt + 989778 new tokens)
rollout wall time      = 0.47 h over Slurm jobs ['523865']
throughput             = 9341 episodes/hour, 0.4 s/episode (amortised), 96475 tok/s processed, 584 tok/s generated
model load             = 61 s
smoke                  = {'status': 'PASS', 'batch_invariance': {'wave_sizes': [96, 192], 'identical_trajectories': 136, 'n': 192}, 'recommended_wave_size': 192, 'estimated_full_hours': 0.43044523232513004}
```

## Synthetic teacher quality (same frozen episodes as the Bayesian teachers)

`p_best@10` = reference-posterior (200k grid particles, tau 0.1) mass on the true best unseen movie after the 10 answers; `ref-EIG optimal` = fraction of questions attaining the maximal BALD-EIG under that posterior (ties counted).

| split | teacher | N | Success@10 | top1 (Stage-1) | norm rank | norm regret | ref-EIG optimal | ref-EIG regret (nats) | p_best@10 | valid / repeat / no-pref | wall s/ep |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| train | Llama-3.1-70B-Instruct | 3600 | 0.078 ± 0.004 | 0.077 ± 0.004 | 0.409 ± 0.005 | 0.450 ± 0.005 | 0.002 ± 0.000 | 0.269 ± 0.001 | 0.253 ± 0.003 | 1.000 / 0.000 / 0.005 | 0.36 |
| train | ELBO+EIG (reference) | 3600 | 0.434 ± 0.008 | 0.433 ± 0.008 | 0.063 ± 0.002 | 0.103 ± 0.002 | 0.142 ± 0.002 | 0.055 ± 0.000 | 0.348 ± 0.004 | 1.000 / 0.049 / 0.008 | 3.34 |
| train | ELBO+Random (reference) | 3600 | 0.385 ± 0.008 | 0.384 ± 0.008 | 0.082 ± 0.002 | 0.128 ± 0.003 | 0.005 ± 0.000 | 0.203 ± 0.001 | 0.281 ± 0.003 | 1.000 / 0.023 / 0.006 | 3.03 |
| train | ELBO+Uncertainty (reference) | 3600 | 0.444 ± 0.008 | 0.444 ± 0.008 | 0.060 ± 0.002 | 0.099 ± 0.002 | 0.015 ± 0.001 | 0.122 ± 0.000 | 0.356 ± 0.004 | 1.000 / 0.013 / 0.014 | 3.11 |
| train | Particle-Bayes+EIG (reference) | 3600 | 0.546 ± 0.008 | 0.544 ± 0.008 | 0.040 ± 0.001 | 0.066 ± 0.002 | 0.841 ± 0.002 | 0.001 ± 0.000 | 0.396 ± 0.004 | 1.000 / 0.022 / 0.028 | 53.94 |
| val | Llama-3.1-70B-Instruct | 400 | 0.100 ± 0.015 | 0.100 ± 0.015 | 0.432 ± 0.017 | 0.463 ± 0.014 | 0.002 ± 0.001 | 0.273 ± 0.003 | 0.245 ± 0.010 | 1.000 / 0.000 / 0.006 | 0.36 |
| val | ELBO+EIG (reference) | 400 | 0.415 ± 0.025 | 0.415 ± 0.025 | 0.069 ± 0.006 | 0.109 ± 0.007 | 0.149 ± 0.006 | 0.052 ± 0.001 | 0.362 ± 0.012 | 1.000 / 0.049 / 0.011 | 3.14 |
| val | ELBO+Random (reference) | 400 | 0.398 ± 0.024 | 0.393 ± 0.024 | 0.077 ± 0.006 | 0.116 ± 0.008 | 0.005 ± 0.001 | 0.200 ± 0.002 | 0.296 ± 0.011 | 1.000 / 0.019 / 0.007 | 2.91 |
| val | ELBO+Uncertainty (reference) | 400 | 0.470 ± 0.025 | 0.468 ± 0.025 | 0.059 ± 0.005 | 0.097 ± 0.007 | 0.020 ± 0.002 | 0.127 ± 0.002 | 0.365 ± 0.011 | 1.000 / 0.017 / 0.014 | 3.01 |
| val | Particle-Bayes+EIG (reference) | 400 | 0.562 ± 0.025 | 0.560 ± 0.025 | 0.034 ± 0.003 | 0.059 ± 0.005 | 0.838 ± 0.006 | 0.001 ± 0.000 | 0.401 ± 0.013 | 1.000 / 0.027 / 0.035 | 51.54 |
| synthetic_test | Llama-3.1-70B-Instruct | 400 | 0.062 ± 0.012 | 0.062 ± 0.012 | 0.396 ± 0.016 | 0.438 ± 0.014 | 0.002 ± 0.001 | 0.264 ± 0.003 | 0.253 ± 0.009 | 1.000 / 0.000 / 0.004 | 0.37 |
| synthetic_test | ELBO+EIG (reference) | 400 | 0.472 ± 0.025 | 0.472 ± 0.025 | 0.066 ± 0.007 | 0.100 ± 0.007 | 0.142 ± 0.005 | 0.058 ± 0.001 | 0.356 ± 0.012 | 1.000 / 0.060 / 0.009 | 3.25 |
| synthetic_test | ELBO+Random (reference) | 400 | 0.420 ± 0.025 | 0.420 ± 0.025 | 0.081 ± 0.007 | 0.119 ± 0.008 | 0.006 ± 0.001 | 0.202 ± 0.002 | 0.288 ± 0.010 | 1.000 / 0.019 / 0.004 | 2.97 |
| synthetic_test | ELBO+Uncertainty (reference) | 400 | 0.485 ± 0.025 | 0.485 ± 0.025 | 0.049 ± 0.005 | 0.082 ± 0.006 | 0.012 ± 0.002 | 0.123 ± 0.001 | 0.363 ± 0.011 | 1.000 / 0.015 / 0.013 | 3.05 |
| synthetic_test | Particle-Bayes+EIG (reference) | 400 | 0.562 ± 0.025 | 0.562 ± 0.025 | 0.036 ± 0.004 | 0.062 ± 0.005 | 0.838 ± 0.006 | 0.001 ± 0.000 | 0.405 ± 0.012 | 1.000 / 0.026 / 0.033 | 51.45 |

## Format / protocol

```text
train: valid question rate 1.000, repeated 0.000, in legal set 1.000, final parse 1.000, prompt tokens/turn 3341, new tokens/turn 21.4, distinct pairs/episode 10.00
train: first question top-5 [('0-1', 1373), ('0-2', 275), ('0-4', 200), ('0-6', 183), ('0-5', 171)] (40 distinct)
val: valid question rate 1.000, repeated 0.000, in legal set 1.000, final parse 1.000, prompt tokens/turn 3337, new tokens/turn 21.2, distinct pairs/episode 10.00
val: first question top-5 [('0-1', 100), ('0-2', 60), ('0-10', 40), ('0-7', 40), ('1-6', 20)] (12 distinct)
synthetic_test: valid question rate 1.000, repeated 0.000, in legal set 1.000, final parse 1.000, prompt tokens/turn 3336, new tokens/turn 21.3, distinct pairs/episode 10.00
synthetic_test: first question top-5 [('0-3', 60), ('0-2', 60), ('0-8', 40), ('0-4', 40), ('0-1', 20)] (15 distinct)
```

## Per-turn reference-posterior curves (train split)

```text
70B  ref-EIG optimal (q=1..10): 0.00 0.01 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
70B  ref-EIG regret  (q=1..10): 0.12 0.17 0.23 0.25 0.28 0.30 0.31 0.34 0.35 0.35
70B  p_best          (t=0..10): 0.10 0.11 0.13 0.15 0.17 0.18 0.20 0.21 0.23 0.24 0.25
ELBO+EIG             p_best (t=0..10): 0.10 0.12 0.14 0.17 0.19 0.22 0.25 0.28 0.30 0.33 0.35
ELBO+Random          p_best (t=0..10): 0.10 0.11 0.13 0.15 0.17 0.19 0.21 0.23 0.25 0.26 0.28
ELBO+Uncertainty     p_best (t=0..10): 0.10 0.12 0.14 0.17 0.19 0.22 0.24 0.27 0.30 0.33 0.36
Particle-Bayes+EIG   p_best (t=0..10): 0.10 0.12 0.14 0.17 0.20 0.23 0.26 0.30 0.33 0.37 0.40
```

Synthetic-bank numbers are not expected to equal official-row numbers.  The LLM teacher emits one recommendation, so only single-recommendation metrics apply (D10); its question validity is 1.000 by construction (legal-string constraint), so the comparison with the Bayesian teachers is about decision quality, not formatting.
