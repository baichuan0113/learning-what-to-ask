# Stage-3 TRACK C preflight: stage3_c_word_official400_seed0 (word, c protocol)

Generated 2026-09-17T00:07:33-0500 on slogin-01 with /path/to/conda/envs/mtp_circuit_train/bin/python

| Check | Status | Detail |
|---|---|---|
| c_protocol.py copy identical to the reference | PASS | /path/to/REPO_ROOT/stage2/word/hpc_bundle_word/evaluation/official/c_protocol.py |
| c unit tests | PASS | 11 passed in 0.03s |
| Canonical data QC (100 % round trip) recorded | PASS | /path/to/REPO_ROOT/stage3/docs/canonical_qc.md |
| Track C prompt files equal prompts_c_manifest.json (sources unchanged, outputs unchanged) | PASS | 7 files verified |
| Evaluator imports (interactive_environment, s3_protocol, model_loader) | PASS | /path/to/REPO_ROOT/stage2/word/hpc_bundle_word/evaluation/official |
| Rows resolve (expected 400) | PASS | 400 rows |
| Official manifest file hash pinned | PASS | /path/to/REPO_ROOT/stage2/word/hpc_bundle_word/data/word_guess/official_test_manifest.json |
| Prompt template hash pinned (Track C word instruction under prompts_c) | PASS | /path/to/REPO_ROOT/stage3/prompts_c/word/word_guess_instruction.txt ce361d65cea58d74 |
| Prompt starts with the task-agnostic wrapper and mentions no native tag | PASS |  |
| Frozen list verifies: data/word_guess_stage2/frozen/word_pre_job_d_v1_sha256.txt | PASS | all files match |
| Frozen list verifies: data/word_guess_stage2/frozen/word_sft_v2_sha256.txt | PASS | all files match |
| Conditions declared, every condition under protocol c | PASS | {'base': 'c', 's3b_c_student': 'c', 's3a_c_student': 'c', 's3c_c_student': 'c'} |
| c decoding budgets = c_protocol.BUDGETS ({'max_new_tokens': 1024}) | PASS | 1024 |
| One greedy decoding config (do_sample false, 1 beam, batch 1, bf16, sdpa, seed 0) | PASS |  |
| s3b_c_student: adapter present | WARN | /path/to/REPO_ROOT/stage3/outputs/train_S3B_c_movie_circuit_to_word_seed0/adapter_final (expected from the chained training job) |
| s3a_c_student: adapter present | WARN | /path/to/REPO_ROOT/stage3/outputs/train_S3A_c_movie_word_to_circuit_seed0/adapter_final (expected from the chained training job) |
| s3c_c_student: adapter present | WARN | /path/to/REPO_ROOT/stage3/outputs/train_S3C_c_circuit_word_to_movie_seed0/adapter_final (expected from the chained training job) |
| Distinct adapters per student | PASS | {} |
| Same tokenizer for every condition (base == every student's training tokenizer) | PASS | vocab d88413ace7cb; 0 training tokenizers |
| Pad token as in training | PASS | </finetune_right_pad_id/> |
| Base checkpoint available locally | PASS | /path/to/home/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659 |
| Output directory unique | PASS | /path/to/REPO_ROOT/stage3/outputs/c_word_official400_seed0 |
| Evaluator pytest (evaluation/official/tests) | PASS | 10 passed in 4.51s |
| Slurm script (batch partition, account, gpu count, offline env, no sbatch inside, driver call) | PASS | /path/to/REPO_ROOT/stage3/scripts/stage3_c_word.sbatch (gpu:8) |
| sbatch NOT executed by this preflight | PASS | the human submits |

```text
READY FOR SBATCH (WARN: s3b_c_student: adapter present, s3a_c_student: adapter present, s3c_c_student: adapter present)
```

```text
Submit:  sbatch /path/to/REPO_ROOT/stage3/scripts/stage3_c_word.sbatch
```
