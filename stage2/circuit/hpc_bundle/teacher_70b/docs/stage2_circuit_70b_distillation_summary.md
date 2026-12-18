# Stage 2 Circuit Decoding — strong 70B teacher → 8B distillation: summary

Generated 2026-09-11T02:28:27-0500. Plan: `stepbystep/stage2_circuit_llama31_70b_instruct_teacher_to_8b_full_pipeline_plan.md`. All artifacts live under `hpc_bundle/teacher_70b/` (code, configs, scripts, docs, logs), `data/circuit_decoding/master_traces_70b/`, `data/circuit_decoding/sft/circuit_sft_70b_v1/`, `outputs/stage2_circuit/llama31_70b_instruct_teacher_llama31_8b_lora_seed0/` and `outputs/stage2_circuit/eval_official300_base_elboeig_70bdistill_seed0/`.

Question: is ELBO+EIG distillation effective because it provides a particularly good information-seeking teacher, or can a much larger general LLM (Llama-3.1-70B-Instruct) generate equally useful supervision for the same 8B student?

## Slurm jobs

```text
2026-09-10T23:01:42Z  from=t70  T70=519293  S70=519294  E70=519295
2026-09-11T01:32:42Z  from=t70  T70=519540  S70=519541  E70=519542
2026-09-11T03:18:22Z  from=t70  T70=519559  S70=519560  E70=519561
```

## 70B teacher

```text
teacher model/revision     = meta-llama/Llama-3.1-70B-Instruct @ 1605565b47bb9346c5515c34102e054115b4f98b
precision / TP / GPUs      = torch.bfloat16 / 4 / 4 x NVIDIA A100-SXM4-80GB  (vLLM 0.11.0)
decoding                   = greedy, seed 0, query constraint = choice (remaining legal queries), final constraint = regex (24 bits)
rollout runtime            = 0.19 h, 19725 episodes/h, 0.2 s/episode; model load 73 s; Slurm ['519559']
train / val trace counts   = 3397 / 435   (QC PASS)
smoke benchmark            = PASS; recommended wave size 24; batch invariance {'wave_sizes': [8, 24], 'identical_trajectories': 20, 'n': 24}
```

| split | teacher | Success@18 | Bit Acc@18 | Ident@12 (proxy Success@12) | Ident@18 | EIG-optimal | mean EIG regret | valid / invalid / repeat |
|---|---|---:|---:|---:|---:|---:|---:|---|
| train | Llama-3.1-70B-Instruct | 0.002 | 0.686 | 0.034 | 0.449 | 0.300 | 0.340 | 1.000 / 0.000 / 0.000 |
| train | ELBO+EIG (reference, same episodes) | 1.000 | 1.000 | 0.635 (Success@12 0.760) | 1.000 | 0.963 | 0.002 | 1.000 / 0 / 0 |
| val | Llama-3.1-70B-Instruct | 0.000 | 0.684 | 0.016 | 0.402 | 0.284 | 0.347 | 1.000 / 0.000 / 0.000 |
| val | ELBO+EIG (reference, same episodes) | 1.000 | 1.000 | 0.628 (Success@12 0.798) | 1.000 | 0.959 | 0.003 | 1.000 / 0 / 0 |

Per inventory (train): 3/3/0: 70B Success@18 0.000 vs ELBO+EIG 1.000; 3/3/1: 70B Success@18 0.004 vs ELBO+EIG 1.000; 1/5/2: 70B Success@18 0.000 vs ELBO+EIG 1.000

## Frozen 70B SFT

```text
train rows = 3397  sha256 = 4d81281a2b21db3814d1f71771d8c08ddbc5004dac9c7aa6a2ef38d2416ff996
val   rows = 435  sha256 = d82def0efdc45e430579a52fbd030d8504b1dbeba8114fcf9fb6e43d04b0d699
SFT QC = PASS; frozen manifest = circuit_70b_teacher_sft_v1 (2026-09-11T03:40:25+00:00); prompt hash = a598c05cd22700ee…; bank hash = 23f63645c6928ef4…
```

## Distilled 8B (Job S70)

```text
base model            = meta-llama/Llama-3.1-8B-Instruct   (same as ELBO+EIG student: meta-llama/Llama-3.1-8B-Instruct)
LoRA                  = r 32 / alpha 64 / dropout 0.05 on q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
training              = 3 epochs, lr 0.0002, global batch 16, max_seq_length 2048, adamw_torch_fused, wd 0.01, cosine warmup 0.03, seed 0
train / val rows      = 3397 / 435  (longest 949 tokens, 0 truncated)
best eval loss        = 0.0160  (ELBO+EIG student: 0.0608)
training runtime      = 31.7 min on 2 GPUs, peak 19.8 GiB; Slurm 519560
adapter               = /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/outputs/stage2_circuit/llama31_70b_instruct_teacher_llama31_8b_lora_seed0/adapter_final/adapter_model.safetensors
adapter sha256        = ff01ad362a4121941a4e9f7a17f0b6e4a47d7402707a9d5093125d257a3cd416
format smoke          = PASS {'first_query': 8, 'mid_query': 8, 'final_guess': 8}
```

## Official 300 (Job E70, one frozen evaluator for all three conditions)

| Model | Teacher source | Success@18 | Bit Acc | Valid Query | Repeat | EIG Optimal | EIG Regret |
|---|---|---:|---:|---:|---:|---:|---:|
| Base Llama-3.1-8B-Instruct | none | 0.000 | 0.380 | 0.909 | 0.000 | 0.239 | 0.355 |
| 8B ← ELBO+EIG | ELBO+EIG Bayesian teacher | 0.920 | 0.996 | 1.000 | 0.000 | 0.954 | 0.014 |
| 8B ← Llama-3.1-70B-Instruct | 70B LLM teacher | 0.000 | 0.619 | 1.000 | 0.000 | 0.300 | 0.340 |

Per inventory (Success@18 / Bit Acc):

| Model | 3/3/0 | 3/3/1 | 1/5/2 |
|---|---:|---:|---:|
| Base Llama-3.1-8B-Instruct | 0.000 / 0.300 | 0.000 / 0.393 | 0.000 / 0.448 |
| 8B ← ELBO+EIG | 1.000 / 1.000 | 0.840 / 0.991 | 0.920 / 0.996 |
| 8B ← Llama-3.1-70B-Instruct | 0.000 / 0.588 | 0.000 / 0.592 | 0.000 / 0.675 |

Paired comparisons (same 300 rows):

| B vs A | B only | A only | both | neither | McNemar p | Success diff B−A [95% CI] |
|---|---:|---:|---:|---:|---:|---|
| 8B ← ELBO+EIG vs Base Llama-3.1-8B-Instruct | 276 | 0 | 0 | 24 | 1.65e-83 | +0.920 [+0.887, +0.950] |
| 8B ← Llama-3.1-70B-Instruct vs Base Llama-3.1-8B-Instruct | 0 | 0 | 0 | 300 | 1 | +0.000 [+0.000, +0.000] |
| 8B ← Llama-3.1-70B-Instruct vs 8B ← ELBO+EIG | 0 | 276 | 0 | 24 | 1.65e-83 | -0.920 [-0.950, -0.887] |

Reproducibility vs the earlier two-condition run (Slurm 516651, same adapters, same prompt/rows, evaluator generalised to N conditions):

| Condition | earlier Success@18 | this run | earlier Bit Acc | this run |
|---|---:|---:|---:|---:|
| Base | 0.000 | 0.000 | 0.380 | 0.380 |
| 8B ← ELBO+EIG | 0.920 | 0.920 | 0.996 | 0.996 |

**Headline (paired 95% CI, one seed, greedy):** ELBO+EIG-distilled > 70B-distilled. Success@18 70B-distilled 0.000 vs ELBO+EIG-distilled 0.920 vs base 0.000; difference (70B − ELBO+EIG) -0.920 [-0.950, -0.887], McNemar p = 1.65e-83.

## Controlled-design confirmation

```text
same synthetic Episode Bank         : PASS
same train/val episode IDs          : PASS
same 8B base checkpoint             : PASS
same 8B LoRA/training recipe        : PASS
same SFT trajectory count           : PASS
same official 300 rows              : PASS
same evaluation prompt              : PASS
same evaluation decoding/scorer     : PASS
```

Notes: the teacher's Success@12 is not directly defined for a single-final-guess LLM teacher; the post-hoc exact-posterior identification rate after 12 queries is reported as the proxy. Both distilled students use one training seed; no seed-robustness claim is made. The 70B teacher was decoded with constrained choice/regex outputs (public legal-action grammar only; no EIG or posterior information), so its query validity is 1.0 by construction and its comparison with ELBO+EIG is about decision quality, not formatting.
