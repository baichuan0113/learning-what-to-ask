# Stage 2 Circuit Decoding — Pre-Job-D readiness report

Generated: 2026-09-08T14:15:16+00:00  
Overall status: **READY**

## Environment source

```text
execution root:        /path/to/REPO_ROOT/stage2/circuit/hpc_bundle
active bank:           /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/data/circuit_decoding/episode_bank_main  (bank_name=main, 4296 episodes)
bank manifest hash:    23f63645c6928ef4857279e9a33d235e5642f2f7b4c283f6ca9afa37be8ba94a  (sha256 of bank_manifest.json)
official manifest hash:a4852bcb6c8fc1461e86a358cea5f433d304d15a0558fd63f50ba20713f9fef8  (file) / 71c7e18489aa21e1656186d905ca30c8c1cb5a759cc46957b9242cc575a2343c (exclusion set)
MTP_OFFLINE status:    1 (all stages run with MTP_OFFLINE=1; frozen manifest used)
python:                3.11.16
```

## Teacher source files (hpc_bundle, reused unchanged except the backward-compatible MAP capture)

| file | sha256 |
|---|---|
| `circuit_validation.py` | `d85faf8f4b0947ad4c092b1a01cc1509b0368d5cf9509ee2878dff4d6fe09106` |
| `circuit_hypotheses.py` | `053b1af828b7b4b270c7eb5878ccc846db97f6685fc69c599ca81742371ade9f` |
| `bank_adapter.py` | `e9e1002808ca7791163f38d5e30ac590a8f21298464cfce1ad3bc5c92fdc405a` |

Pristine `circuit_validation.py` (before MAP capture) sha256 is recorded in `tests/golden/stage1_golden.json` (`source_sha256`); the regression test `tests/test_stage1_trace_capture_regression.py` verifies bit-identical outputs.

## Master Trace results (circuit_master_trace_v1)

| teacher | split | traces | Success@18 | Bit acc@18 | stable solve turn (24) | oracle agreement t<=18 | exact-EIG regret bits | path | sha256 | QC |
|---|---|---:|---|---|---|---|---|---|---|---|
| ELBO+EIG | train | 3397 | 1.000 ± 0.000 | 1.000 ± 0.000 | 11.43 ± 0.03 | 0.963 ± 0.001 | 0.002 ± 0.000 | `data/circuit_decoding/master_traces/train/elbo_eig.jsonl` | `52c43d38c9474365…` | PASS |
| ELBO+EIG | val | 435 | 1.000 ± 0.000 | 1.000 ± 0.000 | 11.54 ± 0.08 | 0.959 ± 0.002 | 0.003 ± 0.001 | `data/circuit_decoding/master_traces/val/elbo_eig.jsonl` | `35dfac11b84f78f8…` | PASS |
| ELBO+Random | train | 3397 | 0.730 ± 0.008 | 0.975 ± 0.001 | 16.93 ± 0.06 | 0.284 ± 0.002 | 0.309 ± 0.002 | `data/circuit_decoding/master_traces/train/elbo_random.jsonl` | `8a92a56cd59740c8…` | PASS |
| ELBO+Random | val | 435 | 0.740 ± 0.021 | 0.975 ± 0.002 | 17.02 ± 0.15 | 0.281 ± 0.007 | 0.304 ± 0.005 | `data/circuit_decoding/master_traces/val/elbo_random.jsonl` | `8690427a2b778742…` | PASS |
| Exact Bayes+EIG | train | 3397 | 1.000 ± 0.000 | 1.000 ± 0.000 | 11.38 ± 0.03 | 1.000 ± 0.000 | 0.000 ± 0.000 | `data/circuit_decoding/master_traces/train/exact_bayes_eig.jsonl` | `3b94250fcbde4202…` | PASS |
| Exact Bayes+EIG | val | 435 | 1.000 ± 0.000 | 1.000 ± 0.000 | 11.52 ± 0.08 | 1.000 ± 0.000 | 0.000 ± 0.000 | `data/circuit_decoding/master_traces/val/exact_bayes_eig.jsonl` | `8daa8c0773a27b5c…` | PASS |

Master Trace QC: **PASS** (26 checks). Ordering checks: elbo_eig_vs_random_success@18=PASS; elbo_eig_vs_random_solve_turn=PASS; elbo_eig_vs_exact_success@18=PASS; exact_bayes_rarely_fails=PASS

## SFT datasets (circuit_sft_v1)

| teacher | split | rows | query targets | final targets | chars/dialogue mean / p95 / max | messages | path | sha256 | QC |
|---|---|---:|---:|---:|---|---:|---|---|---|
| ELBO+EIG | train | 3397 | 61146 | 3397 | 2246 / 2246 / 2246 | 40 | `data/circuit_decoding/sft/circuit_sft_v1/elbo_eig/train.jsonl` | `80bc20c2d7088ac4…` | PASS |
| ELBO+EIG | val | 435 | 7830 | 435 | 2246 / 2246 / 2246 | 40 | `data/circuit_decoding/sft/circuit_sft_v1/elbo_eig/val.jsonl` | `3c72284dc8d055ab…` | PASS |
| ELBO+Random | train | 3397 | 61146 | 3397 | 2246 / 2246 / 2246 | 40 | `data/circuit_decoding/sft/circuit_sft_v1/elbo_random/train.jsonl` | `e8c816e0f79fe55d…` | PASS |
| ELBO+Random | val | 435 | 7830 | 435 | 2246 / 2246 / 2246 | 40 | `data/circuit_decoding/sft/circuit_sft_v1/elbo_random/val.jsonl` | `cf99893f3eb13382…` | PASS |
| Exact Bayes+EIG | train | 3397 | 61146 | 3397 | 2246 / 2246 / 2246 | 40 | `data/circuit_decoding/sft/circuit_sft_v1/exact_bayes_eig/train.jsonl` | `74ad93a1db0e59f9…` | PASS |
| Exact Bayes+EIG | val | 435 | 7830 | 435 | 2246 / 2246 / 2246 | 40 | `data/circuit_decoding/sft/circuit_sft_v1/exact_bayes_eig/val.jsonl` | `cbd7b4d34ec861f9…` | PASS |

Token statistics: computed for locally cached candidate tokenizers ['Qwen/Qwen3-8B', 'meta-llama/Llama-3.1-8B-Instruct']; intended student tokenizer: PENDING (student model not chosen; token statistics above are for locally cached candidate tokenizers only). See `data/circuit_decoding/sft/circuit_sft_v1/report.md`.

## Controlled checks

```text
same Episode Bank:           PASS
same split:                  PASS
same theta multiset:         PASS
official overlap = 0:        PASS
hidden-state leakage = 0:    PASS
future-turn leakage = 0:     PASS
trace-to-SFT fidelity:       PASS
all tests passing:           PASS
Master Trace QC:             PASS
SFT QC:                      PASS
teacher ordering sanity:     PASS
tests: 52 passed in 34.41s
```

## Prompt template

- Frozen canonical template (plan section 24, option 3): the exact upstream MTP `instruction.txt` / `last_turn_prompt.txt` files were **not present** in the supplied bundle or parent repository, so one canonical template was written from the documented protocol and frozen (see `prompts/README.md`).
- prompt-template sha256: `a598c05cd22700ee34b9587cdf751a3f53993388e3001c2115772ef45bda83d7`
- `prompts/circuit_decoding_instruction.txt`: `723cad5c1694b6339606d62f68a22157bfc9c9a2fe1604f4c605e165b1a62f1f`
- `prompts/circuit_decoding_last_turn_prompt.txt`: `d99f2913caa3605c337370f6f912ac7cee4c707b01cff00e435a074a1a8b48cd`

## Inventory sampling (NOT applied)

| inventory | train rows | natural p | suggested per-row weight |
|---|---:|---:|---:|
| 1/5/2 | 1570 | 0.462 | 0.721 |
| 3/3/0 | 242 | 0.071 | 4.679 |
| 3/3/1 | 1585 | 0.467 | 0.714 |

Source: `data/circuit_decoding/master_traces/reports/inventory_sampling_suggestion.json` (applied = false). Natural-bank vs inventory-balanced sampling is an explicit Job-D decision.

## Scope guard

No Job-D A100 request, no student SFT started, no Job-D sbatch submitted, no LoRA/full fine-tuning, no student evaluated on the official 300-row set, official test manifest unmodified (file sha256 `a4852bcb6c8fc1461e86a358cea5f433d304d15a0558fd63f50ba20713f9fef8`). ROLLOUT_REPLICATES = 1 (s = 0); the rollout code accepts `--replicate s` for later multi-seed runs. Note: this cluster has no CPU partition and rejects jobs without a GPU request, so the CPU-only pipeline job carries `--gres=gpu:1` with CUDA_VISIBLE_DEVICES emptied (GPU allocated by scheduler policy, never used: CUDA_VISIBLE_DEVICES='').

## Job-D-ready paths

```text
ELBO+EIG train:            /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/data/circuit_decoding/sft/circuit_sft_v1/elbo_eig/train.jsonl
ELBO+EIG val:              /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/data/circuit_decoding/sft/circuit_sft_v1/elbo_eig/val.jsonl

ELBO+Random train:         /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/data/circuit_decoding/sft/circuit_sft_v1/elbo_random/train.jsonl
ELBO+Random val:           /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/data/circuit_decoding/sft/circuit_sft_v1/elbo_random/val.jsonl

Exact Bayes+EIG train:     /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/data/circuit_decoding/sft/circuit_sft_v1/exact_bayes_eig/train.jsonl
Exact Bayes+EIG val:       /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/data/circuit_decoding/sft/circuit_sft_v1/exact_bayes_eig/val.jsonl

prompt-template hash:      a598c05cd22700ee34b9587cdf751a3f53993388e3001c2115772ef45bda83d7
frozen manifest:           /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/data/circuit_decoding/frozen/circuit_pre_job_d_v1_manifest.json
```
