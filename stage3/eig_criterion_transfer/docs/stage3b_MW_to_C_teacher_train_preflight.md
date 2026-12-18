# Stage 3b training preflight: stage3b_MW_to_C_teacher

Generated 2026-09-17T13:27:15-0500 on slogin-01

| Check | Status | Detail |
|---|---|---|
| Direction / condition / held-out declared | PASS | MW_to_C teacher -> held out circuit |
| Source a (movie): files exist, train file == its manifest sha256, not the held-out task | PASS | data/source/movie/train_teacher.jsonl (manifest ok) |
| Source a: teacher_in_set variant | PASS | data/source/movie/train_teacher.jsonl |
| Source b (word): files exist, train file == its manifest sha256, not the held-out task | PASS | data/source/word/train_teacher.jsonl (manifest ok) |
| Source b: teacher_in_set variant | PASS | data/source/word/train_teacher.jsonl |
| Held-out task appears in no data path | PASS |  |
| Recipe equals the Stage-2 anchor (LoRA r32/a64/0.05, 3 epochs, lr 2e-4 cosine, warmup 0.03, AdamW fused wd 0.01, GA 4) | PASS | identical |
| Candidate letters A-H are single prefix-stable tokens after the assistant header | PASS | [32, 33, 34, 35, 36, 37, 38, 39] |
| Token scan movie train: 7200 examples (after dropping low-contrast), tokens mean/p95/max 3387/3517/3552 <= 3840 | PASS |  |
| Token scan movie val: 800 examples (after dropping low-contrast), tokens mean/p95/max 3385/3520/3538 <= 3840 | PASS |  |
| Token scan word train: 2686 examples (after dropping low-contrast), tokens mean/p95/max 422/438/461 <= 3840 | PASS |  |
| Token scan word val: 462 examples (after dropping low-contrast), tokens mean/p95/max 419/434/462 <= 3840 | PASS |  |
| Base checkpoint available locally | PASS | /path/to/home/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots |
| Output directory unique | PASS | /path/to/REPO_ROOT/stage3/eig_criterion_transfer/outputs/train/MW_to_C_teacher |

```text
READY FOR SBATCH
```
