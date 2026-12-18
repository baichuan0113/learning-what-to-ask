# Stage 3b training preflight: stage3b_MW_to_C_soft_lr1e-3

Generated 2026-09-17T16:08:25-0500 on slogin-01

| Check | Status | Detail |
|---|---|---|
| Direction / condition / held-out declared | PASS | MW_to_C soft -> held out circuit |
| Source a (movie): files exist, train file == its manifest sha256, not the held-out task | PASS | data/source/movie/train.jsonl (manifest ok) |
| Source a: random_set variant | PASS | data/source/movie/train.jsonl |
| Source b (word): files exist, train file == its manifest sha256, not the held-out task | PASS | data/source/word/train.jsonl (manifest ok) |
| Source b: random_set variant | PASS | data/source/word/train.jsonl |
| Held-out task appears in no data path | PASS |  |
| Recipe equals the Stage-2 anchor (LoRA r32/a64/0.05, 3 epochs, lr 2e-4 cosine, warmup 0.03, AdamW fused wd 0.01, GA 4) | WARN | declared PROBE (source-validation hyperparameter selection): ['training.num_train_epochs', 'training.learning_rate'] |
| Candidate letters A-H are single prefix-stable tokens after the assistant header | PASS | [32, 33, 34, 35, 36, 37, 38, 39] |
| Base checkpoint available locally | PASS | /path/to/home/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots |
| Output directory unique | PASS | /path/to/REPO_ROOT/stage3/eig_criterion_transfer/outputs/train/MW_to_C_soft_lr1e-3 |

```text
READY FOR SBATCH
```
