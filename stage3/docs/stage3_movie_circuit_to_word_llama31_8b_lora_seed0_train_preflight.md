# Stage-3 training preflight: stage3_movie_circuit_to_word_llama31_8b_lora_seed0 (S3B: movie + circuit -> held out word)

Generated 2026-09-16T01:25:04-0500 on slogin-01 with /path/to/conda/envs/mtp_circuit_train/bin/python

| Check | Status | Detail |
|---|---|---|
| Run / held-out task declared | PASS | S3B -> held out word |
| Source a (movie): subset == manifest, Stage-2 source == frozen list, val file recorded | PASS | movie_1800_seed0.jsonl 15cd2cc91545…; 1800 rows; 10 rows of every group (per-group seeded permutation) |
| Source b (circuit): subset == manifest, Stage-2 source == frozen list, val file recorded | PASS | circuit_1800_seed0.jsonl 774f5eb9bb82…; 1800 rows; distinct truth tables first, proportional per inventory (largest remainder), seeded group shuffle |
| Sources are the two non-held-out tasks | PASS |  |
| Held-out task appears in no data path | PASS |  |
| Recipe equals the Stage-2 anchor (LoRA r32/a64/0.05, 3 epochs, lr 2e-4 cosine, warmup 0.03, AdamW fused wd 0.01, bf16, GA 4, seed 0) | PASS | identical |
| Documented pair-batch differences only (batch 1 pair vs 2, workers 0 vs 4, eval batch 2) | PASS | {'per_device_train_batch_size': (1, 2), 'dataloader_num_workers': (0, 4), 'per_device_eval_batch_size': (2, 2)} |
| 16 dialogues per update, 225 updates per epoch, 675 in total | PASS | 16 dialogues/update |
| max_seq_length 6144, task weights 0.5/0.5, pair unit | PASS |  |
| LoRA target modules are the Llama projections | PASS |  |
| Base checkpoint available locally | PASS | /path/to/home/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659 |
| Token-length scan movie: train 1800 rows, tokens mean/p95/max 4652/4686/4709, supervised mean 1153; val 400 rows max 4686; 0 truncation at 6144; mask exact | PASS |  |
| Token-length scan circuit: train 1800 rows, tokens mean/p95/max 949/949/949, supervised mean 249; val 435 rows max 949; 0 truncation at 6144; mask exact | PASS |  |
| Supervised-token share before weighting (the imbalance the 0.5/0.5 objective neutralises) | PASS | {'movie': '2075335 (82.2 %)', 'circuit': '448200 (17.8 %)'} |
| Output directory unique | PASS | /path/to/REPO_ROOT/stage3/outputs/train_S3B_movie_circuit_to_word_seed0 |
| Pytest (stage3/training/tests) | SKIP | --skip-pytest |
| Slurm script (batch, account, gpu:2, driver with torchrun nproc 2 + post-train checks + report, no sbatch inside) | PASS | /path/to/REPO_ROOT/stage3/scripts/stage3_train_S3B.sbatch |
| sbatch NOT executed by this preflight | PASS | the human submits |

```text
READY FOR SBATCH
```
