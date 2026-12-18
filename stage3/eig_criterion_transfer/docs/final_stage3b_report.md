# Stage 3b final report — cross-task transfer of the EIG criterion (option 1: joint policy + ranking)

Generated 2026-09-18T10:32:02-0500 by `evaluation/final_report.py`.  Plan: `stage3/stepbystep/stage3b_eig_criterion_transfer_implementation_plan.md` + six amendments; option 1 (joint policy + ranking loss, deviation 10 in `docs/implementation_report.md`) chosen by the user on 2026-09-17 after the letter-only ranker stayed at the content-blind marginal in-domain (Case E; appendix A).  Metrics on the contrast examples (EIG spread >= 1e-3); Top-1 is tie-aware; normalized EIG regret = (g_max - g_chosen) / (g_max - g_min) is the primary cross-task metric (section 17.3); NDCG@8 on min-max EIG relevance; pairwise = fraction of candidate pairs (|dEIG| > tol) ordered like the EIG (tied logits count 0.5).  Paired contrasts: episode-clustered bootstrap (10,000 resamples, seed 0), 95 % percentile CI, two-sided bootstrap p.  One seed per condition.

## 0. Status and headline

| Direction (sources -> held-out) | Evaluation used | Status | Case (section 27) | Jobs |
|---|---|---|---|---|
| MW_to_C (movie + word -> circuit) | `configs/eval/circuit_joint_rows300.yaml` (rows < 300) | COMPLETE | **D** | training 532120 soft / 532121 shuffled / 532122 hard; evaluation 532123 (rows 0-99) -> 532257 (rows 0-299) |
| MC_to_W (movie + circuit -> word) | `configs/eval/word_joint_rows400.yaml` (rows < 400) | COMPLETE | **D** | training 532251 soft / 532252 shuffled (failed at its final save on a HOME disk-quota error after 675/675 updates; adapter_final rebuilt from checkpoint-675); evaluation 532485 (rows 0-399; 532255 cancelled by the dependency) |
| CW_to_M (circuit + word -> movie) | `configs/eval/movie_joint_rows1000.yaml` (rows < 1000) | COMPLETE | **D** | training 532253 soft / 532254 shuffled; evaluation per condition x variant 532298-532307 (base, joint_soft) + 532272 / 532274 / 532275 + 532308 (summary; rows 0-999) |

Cross-direction rule (section 19): criterion transfer is claimed only if Soft-EIG beats Base AND Shuffled-EIG (95 % CI of both normalized-regret differences below 0) in at least 2 of the 3 directions.  Directions with Case A so far: **0 of 3 evaluated** (0 pending).

**Verdict: CRITERION TRANSFER: NO in all three directions.**

- MW_to_C -> circuit: Case D — source ranking learned, held-out transfer null (Soft-EIG does not beat Base) -> the information-value criterion stays task-specific under two-source training; NEGATIVE transfer: Soft-EIG is significantly worse than Base and Shuffled on held-out regret.
- MC_to_W -> word: Case D — source ranking learned, held-out transfer null (Soft-EIG does not beat Base) -> the information-value criterion stays task-specific under two-source training.
- CW_to_M -> movie: Case D — source ranking learned, held-out transfer null (Soft-EIG does not beat Base) -> the information-value criterion stays task-specific under two-source training; NEGATIVE transfer: Soft-EIG is significantly worse than Shuffled on held-out regret.

## 1. Design recap

- Conditions per direction (all Llama-3.1-8B-Instruct + LoRA r 32 / alpha 64, Stage-2 recipe, lr 2e-4 cosine, 3 epochs x 225 updates, 2 GPUs, seed 0): **Base** (no training); **joint Shuffled-EIG** (same compute, ranking targets permuted within each candidate set — the decisive control); **joint Hard-EIG** (MW -> C only: cross-entropy on a seeded random optimal candidate; never learns even in-domain, so it was dropped for the other two directions); **joint Soft-EIG** (primary: 8-way KL to softmax(EIG / tau)); plus two zero-ranking-training references, the **Track C** cross-task policy student (canonical interface, no ranking loss) and the **Stage-2 in-domain** ELBO+EIG student of the held-out task (ceiling of this ranking interface for a policy student).
- Joint objective (deviation 10): per microbatch 0.5 (CE_dialogue_A + L_rank_A) + 0.5 (CE_dialogue_B + L_rank_B); dialogues = the canonical (Track C) 1,800-row Stage-3 subsets with the Stage-2 assistant-token loss; ranking examples = the Stage 3b source banks (train: 4 states x 1 set per dialogue, low-contrast sets excluded), drawn afresh per epoch; checkpoint = best balanced validation sum (100 val dialogues + the ranking val bank per source).  The held-out task is never read.
- Held-out banks (evaluation only; section 15): official test rows, 4 states x 2 candidate sets per rollout, EIG-greedy and uniform-random history policies, K = 8 legal candidates, letters A-H randomized (hard-target positions balanced).  Circuit official-300 (4,800 examples, 1,140 low-contrast), word official-400 (6,138 / 4,392 low-contrast), movie official-1000 (16,000 / 0).

## 2. Table 0 — joint training runs (validation at the selected checkpoint)

| Direction | Condition | Slurm | updates | runtime min | best ckpt | dialogue CE A / B | rank loss A / B | rank Top-1 A / B (hard, val) | max letter share A / B | adapter sha256 |
|---|---|---|---:|---:|---|---|---|---|---|---|
| MW_to_C | soft (movie / word) | 532120 | 675 | 195 | checkpoint-675 | 0.175 / 0.013 | 0.222 / 0.168 | 0.449 / 0.386 | 0.168 / 0.151 | 16dd94ecfbe4 |
| MW_to_C | shuffled (movie / word) | 532121 | 675 | 195 | checkpoint-675 | 0.163 / 0.018 | 0.357 / 0.337 | 0.147 / 0.116 | 0.745 / 0.983 | dacc465b45f7 |
| MW_to_C | hard (movie / word) | 532122 | 675 | 193 | checkpoint-675 | 0.176 / 0.018 | 2.083 / 2.078 | 0.121 / 0.121 | 0.828 / 0.866 | bba36a93bcc1 |
| MC_to_W | soft (movie / circuit) | 532251 | 675 | 193 | checkpoint-675 | 0.184 / 0.108 | 0.226 / 0.003 | 0.459 / 0.295 | 0.152 / 0.472 | bfc2b7490a22 |
| MC_to_W | shuffled (movie / circuit) | 532252 | 675 | 194 | checkpoint-675 | 0.170 / 0.086 | 0.357 / 0.229 | 0.120 / 0.212 | 0.605 / 0.590 | cb93246c19bc |
| MC_to_W | hard | – | – | – | – | – | – | – | – | not run (Hard-EIG dropped after MW_to_C: it never learns even in-domain) |
| CW_to_M | soft (circuit / word) | 532253 | 675 | 97 | checkpoint-675 | 0.104 / 0.017 | 0.002 / 0.165 | 0.361 / 0.412 | 0.467 / 0.164 | c132cd840e07 |
| CW_to_M | shuffled (circuit / word) | 532254 | 675 | 98 | checkpoint-675 | 0.085 / 0.013 | 0.228 / 0.337 | 0.250 / 0.147 | 0.788 / 0.789 | 62673b2b877d |
| CW_to_M | hard | – | – | – | – | – | – | – | – | not run (Hard-EIG dropped after MW_to_C: it never learns even in-domain) |

Rank loss = KL(softmax(EIG / tau) || model) for soft / shuffled (content-blind marginal ~0.33-0.36), CE for hard (ln 8 = 2.079 at chance).  `adapter_final` is the best-by-validation checkpoint (load_best_model_at_end).

## 3. Table 1 — source validation manipulation check (section 20)

### MW_to_C (movie + word -> circuit)

| Model | source_movie_val: norm regret ↓ / Top-1 ↑ / NDCG ↑ / pairwise ↑ / max letter share | source_word_val: norm regret ↓ / Top-1 ↑ / NDCG ↑ / pairwise ↑ / max letter share |
|---|---|---|
| Base | 0.474 / 0.134 / 0.816 / 0.503 / 0.344 | 0.395 / 0.216 / 0.845 / 0.525 / 0.248 |
| Shuffled-EIG (joint; control) | 0.466 / 0.129 / 0.815 / 0.495 / 0.772 | 0.436 / 0.177 / 0.831 / 0.497 / 0.966 |
| Hard-EIG (joint) | 0.457 / 0.128 / 0.816 / 0.494 / 0.821 | 0.434 / 0.177 / 0.834 / 0.517 / 0.870 |
| Soft-EIG (joint; primary) | 0.227 / 0.453 / 0.907 / 0.731 / 0.165 | 0.141 / 0.454 / 0.947 / 0.777 / 0.166 |
| Track C student (policy only) | 0.449 / 0.174 / 0.821 / 0.517 / 0.339 | 0.377 / 0.210 / 0.850 / 0.540 / 0.215 |
| Stage-2 in-domain student (ceiling) | 0.457 / 0.133 / 0.818 / 0.502 / 0.448 | 0.397 / 0.192 / 0.841 / 0.513 / 0.505 |

Chance Top-1 (tied-optimal fraction): source_movie_val 0.125, source_word_val 0.183.  Requirement: Soft-EIG norm regret < Base on every source bank, non-degenerate letter distribution (max share < 0.9).  PASS for the Soft arm.

### MC_to_W (movie + circuit -> word)

| Model | source_movie_val: norm regret ↓ / Top-1 ↑ / NDCG ↑ / pairwise ↑ / max letter share | source_circuit_val: norm regret ↓ / Top-1 ↑ / NDCG ↑ / pairwise ↑ / max letter share |
|---|---|---|
| Base | 0.474 / 0.134 / 0.816 / 0.503 / 0.344 | 0.429 / 0.399 / 0.844 / 0.455 / 0.413 |
| Shuffled-EIG (joint; control) | 0.473 / 0.122 / 0.811 / 0.488 / 0.647 | 0.272 / 0.531 / 0.875 / 0.507 / 0.560 |
| Soft-EIG (joint; primary) | 0.235 / 0.453 / 0.903 / 0.722 / 0.146 | 0.003 / 0.856 / 0.999 / 0.982 / 0.305 |
| Track C student (policy only) | 0.454 / 0.134 / 0.822 / 0.519 / 0.606 | 0.373 / 0.460 / 0.855 / 0.490 / 0.680 |
| Stage-2 in-domain student (ceiling) | 0.448 / 0.126 / 0.821 / 0.509 / 0.919 | 0.309 / 0.481 / 0.873 / 0.515 / 0.495 |

Chance Top-1 (tied-optimal fraction): source_movie_val 0.125, source_circuit_val 0.492.  Requirement: Soft-EIG norm regret < Base on every source bank, non-degenerate letter distribution (max share < 0.9).  PASS for the Soft arm.

### CW_to_M (circuit + word -> movie)

| Model | source_circuit_val: norm regret ↓ / Top-1 ↑ / NDCG ↑ / pairwise ↑ / max letter share | source_word_val: norm regret ↓ / Top-1 ↑ / NDCG ↑ / pairwise ↑ / max letter share |
|---|---|---|
| Base | 0.429 / 0.399 / 0.844 / 0.455 / 0.413 | 0.395 / 0.216 / 0.845 / 0.525 / 0.248 |
| Shuffled-EIG (joint; control) | 0.313 / 0.488 / 0.870 / 0.495 / 0.784 | 0.410 / 0.218 / 0.835 / 0.503 / 0.776 |
| Soft-EIG (joint; primary) | 0.001 / 0.934 / 1.000 / 0.990 / 0.306 | 0.144 / 0.473 / 0.949 / 0.784 / 0.177 |
| Track C student (policy only) | 0.341 / 0.502 / 0.870 / 0.527 / 0.599 | 0.374 / 0.199 / 0.854 / 0.550 / 0.500 |
| Stage-2 in-domain student (ceiling) | 0.499 / 0.349 / 0.833 / 0.440 / 0.301 | 0.415 / 0.222 / 0.838 / 0.521 / 0.933 |

Chance Top-1 (tied-optimal fraction): source_circuit_val 0.492, source_word_val 0.183.  Requirement: Soft-EIG norm regret < Base on every source bank, non-degenerate letter distribution (max share < 0.9).  PASS for the Soft arm.

## 4. Table 2 — held-out EIG criterion transfer (section 26)

### Held-out circuit (MW_to_C)

| Model | n | Top-1 ↑ | norm regret ↓ | NDCG@8 ↑ | pairwise ↑ | raw EIG regret ↓ | EIG-history states: norm regret | random-history states: norm regret | max letter share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 3660 | 0.336 | 0.457 | 0.802 | 0.486 | 0.3381 | 0.480 | 0.441 | 0.380 |
| Shuffled-EIG (joint; control) | 3660 | 0.363 | 0.418 | 0.812 | 0.503 | 0.3163 | 0.439 | 0.404 | 0.919 |
| Hard-EIG (joint) | 3660 | 0.366 | 0.410 | 0.813 | 0.503 | 0.3109 | 0.426 | 0.400 | 0.866 |
| Soft-EIG (joint; primary) | 3660 | 0.289 | 0.509 | 0.793 | 0.471 | 0.3494 | 0.580 | 0.460 | 0.430 |
| Track C student (policy only) | 3660 | 0.307 | 0.500 | 0.783 | 0.441 | 0.3737 | 0.515 | 0.489 | 0.472 |
| Stage-2 in-domain student (ceiling) | 3660 | 0.449 | 0.337 | 0.850 | 0.609 | 0.2474 | 0.352 | 0.326 | 0.535 |

Bank `data/eval/circuit_official300/bank.jsonl` rows < 300; chance Top-1 0.361; uniform-random-choice norm regret 0.419 (pairwise 0.5); low-contrast sets excluded 1140.

### Held-out word (MC_to_W)

| Model | n | Top-1 ↑ | norm regret ↓ | NDCG@8 ↑ | pairwise ↑ | raw EIG regret ↓ | EIG-history states: norm regret | random-history states: norm regret | max letter share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 1746 | 0.191 | 0.385 | 0.848 | 0.531 | 0.3306 | 0.384 | 0.387 | 0.316 |
| Shuffled-EIG (joint; control) | 1746 | 0.160 | 0.450 | 0.826 | 0.494 | 0.3905 | 0.441 | 0.459 | 0.528 |
| Soft-EIG (joint; primary) | 1746 | 0.177 | 0.400 | 0.839 | 0.504 | 0.3414 | 0.397 | 0.402 | 0.219 |
| Track C student (policy only) | 1746 | 0.192 | 0.398 | 0.844 | 0.523 | 0.3403 | 0.392 | 0.404 | 0.325 |
| Stage-2 in-domain student (ceiling) | 1746 | 0.175 | 0.421 | 0.838 | 0.517 | 0.3688 | 0.424 | 0.418 | 0.467 |

Bank `data/eval/word_official400/bank.jsonl` rows < 400; chance Top-1 0.160; uniform-random-choice norm regret 0.442 (pairwise 0.5); low-contrast sets excluded 4392.

### Held-out movie (CW_to_M)

| Model | n | Top-1 ↑ | norm regret ↓ | NDCG@8 ↑ | pairwise ↑ | raw EIG regret ↓ | EIG-history states: norm regret | random-history states: norm regret | max letter share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 16000 | 0.115 | 0.457 | 0.822 | 0.496 | 0.1461 | 0.469 | 0.445 | 0.260 |
| Shuffled-EIG (joint; control) | 16000 | 0.123 | 0.448 | 0.824 | 0.500 | 0.1422 | 0.459 | 0.436 | 0.893 |
| Soft-EIG (joint; primary) | 16000 | 0.112 | 0.458 | 0.822 | 0.499 | 0.1458 | 0.472 | 0.445 | 0.213 |
| Track C student (policy only) | 16000 | 0.123 | 0.445 | 0.825 | 0.503 | 0.1413 | 0.463 | 0.426 | 0.541 |
| Stage-2 in-domain student (ceiling) | 16000 | 0.130 | 0.437 | 0.828 | 0.506 | 0.1392 | 0.448 | 0.426 | 0.924 |

Bank `data/eval/movie_official1000/bank.jsonl` rows < 1000; chance Top-1 0.125; uniform-random-choice norm regret 0.446 (pairwise 0.5); low-contrast sets excluded 0.

## 5. Table 3 — paired contrasts on the held-out banks (B − A; section 18)

### Held-out circuit (MW_to_C)

| B − A | examples / episodes | Δ norm regret ↓ | Δ Top-1 ↑ | Δ NDCG ↑ | Δ pairwise ↑ |
|---|---:|---|---|---|---|
| joint_soft - base | 3660 / 300 | +0.052 [+0.033, +0.071] (p 0.0001) | -0.047 [-0.065, -0.029] (p 0.0001) | -0.009 [-0.014, -0.004] (p 0.0002) | -0.015 [-0.027, -0.003] (p 0.0102) |
| joint_soft - joint_shuffled | 3660 / 300 | +0.091 [+0.068, +0.114] (p 0.0001) | -0.075 [-0.096, -0.054] (p 0.0001) | -0.019 [-0.026, -0.013] (p 0.0001) | -0.033 [-0.049, -0.016] (p 0.0002) |
| joint_shuffled - base | 3660 / 300 | -0.039 [-0.061, -0.016] (p 0.0008) | +0.028 [+0.006, +0.050] (p 0.0116) | +0.010 [+0.004, +0.017] (p 0.0016) | +0.017 [+0.006, +0.029] (p 0.0054) |
| joint_soft - trackc_s3a | 3660 / 300 | +0.009 [-0.010, +0.029] (p 0.363) | -0.019 [-0.036, -0.001] (p 0.0434) | +0.010 [+0.005, +0.015] (p 0.0001) | +0.029 [+0.017, +0.042] (p 0.0001) |
| trackc_s3a - base | 3660 / 300 | +0.043 [+0.023, +0.063] (p 0.0001) | -0.028 [-0.047, -0.009] (p 0.0038) | -0.019 [-0.024, -0.014] (p 0.0001) | -0.045 [-0.054, -0.035] (p 0.0001) |
| indomain_circuit - base | 3660 / 300 | -0.120 [-0.138, -0.102] (p 0.0001) | +0.113 [+0.095, +0.133] (p 0.0001) | +0.049 [+0.044, +0.054] (p 0.0001) | +0.123 [+0.113, +0.134] (p 0.0001) |

### Held-out word (MC_to_W)

| B − A | examples / episodes | Δ norm regret ↓ | Δ Top-1 ↑ | Δ NDCG ↑ | Δ pairwise ↑ |
|---|---:|---|---|---|---|
| joint_soft - base | 1746 / 400 | +0.014 [-0.005, +0.033] (p 0.129) | -0.014 [-0.036, +0.007] (p 0.195) | -0.009 [-0.014, -0.004] (p 0.0002) | -0.026 [-0.036, -0.016] (p 0.0001) |
| joint_soft - joint_shuffled | 1746 / 400 | -0.050 [-0.072, -0.029] (p 0.0001) | +0.017 [-0.007, +0.042] (p 0.184) | +0.013 [+0.008, +0.019] (p 0.0001) | +0.011 [+0.002, +0.019] (p 0.0178) |
| joint_shuffled - base | 1746 / 400 | +0.065 [+0.045, +0.085] (p 0.0001) | -0.032 [-0.054, -0.009] (p 0.0078) | -0.022 [-0.028, -0.017] (p 0.0001) | -0.037 [-0.046, -0.028] (p 0.0001) |
| joint_soft - trackc_s3b | 1746 / 400 | +0.002 [-0.019, +0.021] (p 0.877) | -0.015 [-0.038, +0.007] (p 0.193) | -0.005 [-0.010, +0.000] (p 0.0766) | -0.018 [-0.028, -0.008] (p 0.0004) |
| trackc_s3b - base | 1746 / 400 | +0.013 [-0.005, +0.030] (p 0.147) | +0.001 [-0.019, +0.022] (p 0.952) | -0.004 [-0.008, -0.000] (p 0.0492) | -0.008 [-0.015, -0.001] (p 0.0204) |
| indomain_word - base | 1746 / 400 | +0.036 [+0.015, +0.057] (p 0.0016) | -0.016 [-0.039, +0.007] (p 0.176) | -0.010 [-0.016, -0.005] (p 0.0002) | -0.014 [-0.022, -0.005] (p 0.0016) |

### Held-out movie (CW_to_M)

| B − A | examples / episodes | Δ norm regret ↓ | Δ Top-1 ↑ | Δ NDCG ↑ | Δ pairwise ↑ |
|---|---:|---|---|---|---|
| joint_soft - base | 16000 / 1000 | +0.002 [-0.005, +0.009] (p 0.668) | -0.003 [-0.010, +0.004] (p 0.372) | +0.001 [-0.001, +0.003] (p 0.462) | +0.003 [+0.000, +0.007] (p 0.045) |
| joint_soft - joint_shuffled | 16000 / 1000 | +0.011 [+0.003, +0.018] (p 0.0032) | -0.010 [-0.017, -0.004] (p 0.0028) | -0.002 [-0.004, -0.000] (p 0.0236) | -0.001 [-0.004, +0.002] (p 0.554) |
| joint_shuffled - base | 16000 / 1000 | -0.009 [-0.016, -0.002] (p 0.0158) | +0.007 [+0.000, +0.014] (p 0.04) | +0.003 [+0.001, +0.005] (p 0.0024) | +0.004 [+0.001, +0.007] (p 0.0052) |
| joint_soft - trackc_s3c | 16000 / 1000 | +0.014 [+0.007, +0.021] (p 0.0001) | -0.011 [-0.018, -0.004] (p 0.001) | -0.003 [-0.005, -0.001] (p 0.0018) | -0.003 [-0.007, -0.000] (p 0.0328) |
| trackc_s3c - base | 16000 / 1000 | -0.012 [-0.019, -0.006] (p 0.0001) | +0.008 [+0.002, +0.015] (p 0.0088) | +0.004 [+0.002, +0.005] (p 0.0001) | +0.007 [+0.004, +0.009] (p 0.0001) |
| indomain_movie - base | 16000 / 1000 | -0.020 [-0.027, -0.013] (p 0.0001) | +0.015 [+0.008, +0.022] (p 0.0001) | +0.006 [+0.004, +0.008] (p 0.0001) | +0.010 [+0.007, +0.013] (p 0.0001) |

## 6. Figure 1 data — held-out normalized EIG regret by task x condition (lower is better; raw EIG is never pooled across tasks)

| Held-out task | uniform random | Base | Shuffled-EIG (joint) | Hard-EIG (joint) | Soft-EIG (joint) | Track C policy student | Stage-2 in-domain student |
|---|---:|---:|---:|---:|---:|---:|---:|
| circuit | 0.419 | 0.457 | 0.418 | 0.410 | 0.509 | 0.500 | 0.337 |
| word | 0.442 | 0.385 | 0.450 | n/a | 0.400 | 0.398 | 0.421 |
| movie | 0.446 | 0.457 | 0.448 | n/a | 0.458 | 0.445 | 0.437 |

## 7. Shortcut / leakage diagnostics on the held-out banks (section 21)

### Held-out circuit (MW_to_C)

| Model | variant | Top-1 | norm regret | NDCG | pairwise | note |
|---|---|---:|---:|---:|---:|---|
| Base Llama-3.1-8B-Instruct | none | 0.336 | 0.457 | 0.802 | 0.486 | reference |
| Base Llama-3.1-8B-Instruct | permuted | 0.317 | 0.473 | 0.800 | 0.482 | same payload chosen as unpermuted: 0.253 |
| Base Llama-3.1-8B-Instruct | no_task_name | 0.331 | 0.465 | 0.799 | 0.482 |  |
| Base Llama-3.1-8B-Instruct | no_history | 0.321 | 0.481 | 0.796 | 0.479 |  |
| Base Llama-3.1-8B-Instruct | anon_payload | 0.367 | 0.421 | 0.811 | 0.500 |  |
| JOINT policy + Soft-EIG ranking (MW_to_C; primary) | none | 0.289 | 0.509 | 0.793 | 0.471 | reference |
| JOINT policy + Soft-EIG ranking (MW_to_C; primary) | permuted | 0.284 | 0.515 | 0.792 | 0.470 | same payload chosen as unpermuted: 0.396 |
| JOINT policy + Soft-EIG ranking (MW_to_C; primary) | no_task_name | 0.296 | 0.499 | 0.795 | 0.476 |  |
| JOINT policy + Soft-EIG ranking (MW_to_C; primary) | no_history | 0.222 | 0.634 | 0.760 | 0.436 |  |
| JOINT policy + Soft-EIG ranking (MW_to_C; primary) | anon_payload | 0.361 | 0.423 | 0.811 | 0.499 |  |

permuted: letters A-H re-assigned to the same payloads (a content-based ranker keeps its choice; 'same payload chosen' = agreement rate); no_task_name: task names replaced by generic descriptions; no_history: the dialogue history removed; anon_payload: candidate payloads replaced by anonymous ids (must collapse to chance).

### Held-out word (MC_to_W)

| Model | variant | Top-1 | norm regret | NDCG | pairwise | note |
|---|---|---:|---:|---:|---:|---|
| Base Llama-3.1-8B-Instruct | none | 0.191 | 0.385 | 0.848 | 0.531 | reference |
| Base Llama-3.1-8B-Instruct | permuted | 0.187 | 0.374 | 0.850 | 0.529 | same payload chosen as unpermuted: 0.294 |
| Base Llama-3.1-8B-Instruct | no_task_name | 0.201 | 0.382 | 0.848 | 0.531 |  |
| Base Llama-3.1-8B-Instruct | no_history | 0.191 | 0.385 | 0.848 | 0.529 |  |
| Base Llama-3.1-8B-Instruct | anon_payload | 0.162 | 0.448 | 0.830 | 0.504 |  |
| JOINT policy + Soft-EIG ranking (MC_to_W; primary) | none | 0.177 | 0.400 | 0.839 | 0.504 | reference |
| JOINT policy + Soft-EIG ranking (MC_to_W; primary) | permuted | 0.181 | 0.398 | 0.841 | 0.509 | same payload chosen as unpermuted: 0.545 |
| JOINT policy + Soft-EIG ranking (MC_to_W; primary) | no_task_name | 0.183 | 0.390 | 0.844 | 0.512 |  |
| JOINT policy + Soft-EIG ranking (MC_to_W; primary) | no_history | 0.176 | 0.400 | 0.840 | 0.505 |  |
| JOINT policy + Soft-EIG ranking (MC_to_W; primary) | anon_payload | 0.143 | 0.461 | 0.823 | 0.490 |  |

permuted: letters A-H re-assigned to the same payloads (a content-based ranker keeps its choice; 'same payload chosen' = agreement rate); no_task_name: task names replaced by generic descriptions; no_history: the dialogue history removed; anon_payload: candidate payloads replaced by anonymous ids (must collapse to chance).

### Held-out movie (CW_to_M)

| Model | variant | Top-1 | norm regret | NDCG | pairwise | note |
|---|---|---:|---:|---:|---:|---|
| Base Llama-3.1-8B-Instruct | none | 0.115 | 0.457 | 0.822 | 0.496 | reference |
| Base Llama-3.1-8B-Instruct | permuted | 0.121 | 0.448 | 0.823 | 0.498 | same payload chosen as unpermuted: 0.318 |
| Base Llama-3.1-8B-Instruct | no_task_name | 0.119 | 0.453 | 0.822 | 0.497 |  |
| Base Llama-3.1-8B-Instruct | no_history | 0.126 | 0.440 | 0.826 | 0.503 |  |
| Base Llama-3.1-8B-Instruct | anon_payload | 0.123 | 0.446 | 0.825 | 0.501 |  |
| JOINT policy + Soft-EIG ranking (CW_to_M; primary) | none | 0.112 | 0.458 | 0.822 | 0.499 | reference |
| JOINT policy + Soft-EIG ranking (CW_to_M; primary) | permuted | 0.112 | 0.456 | 0.823 | 0.500 | same payload chosen as unpermuted: 0.628 |
| JOINT policy + Soft-EIG ranking (CW_to_M; primary) | no_task_name | 0.110 | 0.459 | 0.822 | 0.499 |  |
| JOINT policy + Soft-EIG ranking (CW_to_M; primary) | no_history | 0.114 | 0.446 | 0.825 | 0.500 |  |
| JOINT policy + Soft-EIG ranking (CW_to_M; primary) | anon_payload | 0.120 | 0.449 | 0.824 | 0.500 |  |

permuted: letters A-H re-assigned to the same payloads (a content-based ranker keeps its choice; 'same payload chosen' = agreement rate); no_task_name: task names replaced by generic descriptions; no_history: the dialogue history removed; anon_payload: candidate payloads replaced by anonymous ids (must collapse to chance).

## 8. Interpretation (section 27 rules, applied mechanically; section 19 cross-direction rule)

- **MW_to_C -> circuit: Case D** — source ranking learned, held-out transfer null (Soft-EIG does not beat Base) -> the information-value criterion stays task-specific under two-source training; NEGATIVE transfer: Soft-EIG is significantly worse than Base and Shuffled on held-out regret.  Checks: src_ok yes, soft<base no, soft<shuffled no, soft<hard no, hard<base no, soft>base yes, soft>shuffled yes.
- **MC_to_W -> word: Case D** — source ranking learned, held-out transfer null (Soft-EIG does not beat Base) -> the information-value criterion stays task-specific under two-source training.  Checks: src_ok yes, soft<base no, soft<shuffled yes, soft<hard n/a, hard<base n/a, soft>base no, soft>shuffled no.
- **CW_to_M -> movie: Case D** — source ranking learned, held-out transfer null (Soft-EIG does not beat Base) -> the information-value criterion stays task-specific under two-source training; NEGATIVE transfer: Soft-EIG is significantly worse than Shuffled on held-out regret.  Checks: src_ok yes, soft<base no, soft<shuffled no, soft<hard n/a, hard<base n/a, soft>base no, soft>shuffled yes.

Reading guide: Case A = criterion transfer (Soft beats Base and Shuffled); B = Soft also beats Hard; C = generic ranking-format gain (beats Base, not Shuffled); D = source learned, held-out null; E = source not learned.  Section 28: a negative here does not contradict Stage 3a, and a positive ranking result would never be described as full policy transfer.

## Appendix A — letter-only ranking pilot (plan section 14 as written; MW -> C, circuit rows 0-99)

**3 epochs (`docs/pilot_report.md`)** — Case E: source-task ranking not learned in-domain -> the held-out result is uninterpretable.

| Model | held-out circuit: Top-1 / norm regret / pairwise / max letter share | source_movie_val: norm regret / Top-1 / max share | source_word_val: norm regret / Top-1 / max share |
|---|---|---|---|
| Base | 0.184 / 0.529 / 0.442 / 0.399 | 0.474 / 0.134 / 0.344 | 0.395 / 0.216 / 0.248 |
| Shuffled-EIG (letter-only; control) | 0.229 / 0.452 / 0.499 / 0.333 | 0.480 / 0.121 / 0.414 | 0.427 / 0.188 / 0.485 |
| Hard-EIG (letter-only) | 0.237 / 0.427 / 0.499 / 0.679 | 0.475 / 0.131 / 0.594 | 0.422 / 0.181 / 0.558 |
| Soft-EIG (letter-only; primary) | 0.243 / 0.419 / 0.498 / 0.450 | 0.464 / 0.120 / 0.686 | 0.343 / 0.259 / 0.308 |

**epoch 1 (`docs/pilot_report_epoch1.md`)** — Case E: source-task ranking not learned in-domain -> the held-out result is uninterpretable.

| Model | held-out circuit: Top-1 / norm regret / pairwise / max letter share | source_movie_val: norm regret / Top-1 / max share | source_word_val: norm regret / Top-1 / max share |
|---|---|---|---|
| Base | 0.184 / 0.529 / 0.442 / 0.399 | 0.474 / 0.134 / 0.344 | 0.395 / 0.216 / 0.248 |
| Shuffled-EIG (letter-only; control) | 0.253 / 0.413 / 0.504 / 1.000 | 0.478 / 0.116 / 1.000 | 0.443 / 0.166 / 0.991 |
| Hard-EIG (letter-only) | 0.242 / 0.423 / 0.508 / 1.000 | 0.486 / 0.120 / 1.000 | 0.426 / 0.186 / 1.000 |
| Soft-EIG (letter-only; primary) | 0.235 / 0.424 / 0.491 / 0.987 | 0.468 / 0.117 / 0.969 | 0.423 / 0.190 / 0.977 |

**lr 1e-3 probe, epoch 1 (`docs/pilot_report_lrprobe.md`)** — Case E: source-task ranking not learned in-domain -> the held-out result is uninterpretable.

| Model | held-out circuit: Top-1 / norm regret / pairwise / max letter share | source_movie_val: norm regret / Top-1 / max share | source_word_val: norm regret / Top-1 / max share |
|---|---|---|---|
| Base | 0.184 / 0.529 / 0.442 / 0.399 | 0.474 / 0.134 / 0.344 | 0.395 / 0.216 / 0.248 |
| Soft-EIG (letter-only; primary) | 0.218 / 0.443 / 0.494 / 1.000 | 0.467 / 0.126 / 1.000 | 0.463 / 0.188 / 1.000 |

The letter-only ranker (loss on the single candidate-letter token only) never left the content-blind marginal at lr 2e-4 or 1e-3 (train KL flat at ~0.33, one letter for ~100 % of validation examples), so its held-out numbers only reflect the removal of the base's letter-position habit; this motivated option 1.

## Appendix B — manifests (section 25)

- circuit official-300 bank: sha256 `13363ecce4e8b75a…`, 4800 examples (1140 low-contrast), prompt template `dabc064f2836…`, reference `exact version-space EIG (circuit_validation.ExactBayes.eig_bits)`, hard-target letter counts {'A': 619, 'B': 553, 'C': 592, 'D': 592, 'E': 654, 'F': 585, 'G': 630, 'H': 575}.
- word official-400 bank: sha256 `6533ee427ee7e3bf…`, 6138 examples (4392 low-contrast), prompt template `dabc064f2836…`, reference `exact feedback-partition EIG over the consistent set (stage1_word_guess.eig.eig_exact)`, hard-target letter counts {'A': 770, 'B': 731, 'C': 779, 'D': 838, 'E': 754, 'F': 744, 'G': 720, 'H': 802}.
- movie official-1000 bank: sha256 `cede50ce20101b2e…`, 16000 examples (0 low-contrast), prompt template `dabc064f2836…`, reference `200k-particle reference posterior BALD EIG (particle_eig_diagnostics.ReferencePosterior.eig_all_pairs, seed 0, tau 0.1)`, hard-target letter counts {'A': 1985, 'B': 1976, 'C': 1961, 'D': 2058, 'E': 2014, 'F': 1951, 'G': 2110, 'H': 1945}.
- adapter MW_to_C_joint_soft: `outputs/train/MW_to_C_joint_soft/adapter_final` sha256 `16dd94ecfbe4…` (Slurm 532120); config `configs/train/MW_to_C_joint_soft.yaml`.
- adapter MW_to_C_joint_shuffled: `outputs/train/MW_to_C_joint_shuffled/adapter_final` sha256 `dacc465b45f7…` (Slurm 532121); config `configs/train/MW_to_C_joint_shuffled.yaml`.
- adapter MW_to_C_joint_hard: `outputs/train/MW_to_C_joint_hard/adapter_final` sha256 `bba36a93bcc1…` (Slurm 532122); config `configs/train/MW_to_C_joint_hard.yaml`.
- adapter MC_to_W_joint_soft: `outputs/train/MC_to_W_joint_soft/adapter_final` sha256 `bfc2b7490a22…` (Slurm 532251); config `configs/train/MC_to_W_joint_soft.yaml`.
- adapter MC_to_W_joint_shuffled: `outputs/train/MC_to_W_joint_shuffled/adapter_final` sha256 `cb93246c19bc…` (Slurm 532252); config `configs/train/MC_to_W_joint_shuffled.yaml`.
- adapter CW_to_M_joint_soft: `outputs/train/CW_to_M_joint_soft/adapter_final` sha256 `c132cd840e07…` (Slurm 532253); config `configs/train/CW_to_M_joint_soft.yaml`.
- adapter CW_to_M_joint_shuffled: `outputs/train/CW_to_M_joint_shuffled/adapter_final` sha256 `62673b2b877d…` (Slurm 532254); config `configs/train/CW_to_M_joint_shuffled.yaml`.
- Source ranking datasets: `data/source/<task>/{train,val}.manifest.json`; training manifests: `outputs/train/<run>/metrics.json` (base model revision, candidate token ids, prompt hash, LoRA / optimizer config, seeds, data hashes); evaluation: `outputs/eval/<run>/results.json` + per-condition `<bank>/<condition>.jsonl` (stored logits).

## Limits (amendment 6)

This tests valuation among 8 given legal actions only (the candidate generator, legality and read-out are supplied); the free-form Stage 3a negative (repetition beyond the source horizon, no read-out) stands regardless; one seed per condition; the movie reference EIG is the frozen particle approximation, circuit and word are exact; the base's letter-position habit means 'beating the base' alone is not evidence — the Shuffled-EIG arm is the control that matters.
