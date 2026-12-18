# Stage-3 preflight: stage3_p0_word_official400_seed0 (word, s3 protocol)

Generated 2026-09-16T14:00:16-0500 on slogin-02 with /path/to/conda/envs/mtp_circuit_train/bin/python

| Check | Status | Detail |
|---|---|---|
| s3_protocol.py copy identical to the reference | PASS | /path/to/REPO_ROOT/stage2/word/hpc_bundle_word/evaluation/official/s3_protocol.py |
| s3 unit tests | PASS | 6 passed in 0.05s |
| s3 regression on the stored Stage-2 outputs (this task: 0 mismatches) | PASS | records 2423, turns 30146, mismatches 0 (/path/to/REPO_ROOT/stage3/docs/s3_regression.md) |
| Evaluator imports (interactive_environment, s3_protocol, model_loader) | PASS | /path/to/REPO_ROOT/stage2/word/hpc_bundle_word/evaluation/official |
| Rows resolve (expected 400) | PASS | 400 rows |
| Official manifest file hash pinned | PASS | /path/to/REPO_ROOT/stage2/word/hpc_bundle_word/data/word_guess/official_test_manifest.json |
| Prompt template hash pinned (official instruction) | PASS | ce8f759a6e7b8309 |
| Frozen list verifies: data/word_guess_stage2/frozen/word_pre_job_d_v1_sha256.txt | PASS | all files match |
| Frozen list verifies: data/word_guess_stage2/frozen/word_sft_v2_sha256.txt | PASS | all files match |
| Conditions declared, every condition under protocol s3 | PASS | {'base': 's3', 'circuit_elbo_eig_student': 's3', 'movie_elbo_eig_v2_student': 's3'} |
| s3 decoding budgets = plan section 5 ({'max_new_tokens': 1024}) | PASS | 1024 |
| One greedy decoding config (do_sample false, 1 beam, batch 1, bf16, sdpa, seed 0) | PASS |  |
| circuit_elbo_eig_student: adapter is LoRA r=32 on meta-llama/Llama-3.1-8B-Instruct | PASS | /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/outputs/stage2_circuit/elbo_eig_llama31_8b_lora_seed0/adapter_final (r=32, base meta-llama/Llama-3.1-8B-Instruct) |
| circuit_elbo_eig_student: adapter hash file verifies | PASS | verified: 1ef3b782b229b588… |
| circuit_elbo_eig_student: training report COMPLETE + format smoke PASS | PASS | /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/outputs/stage2_circuit/elbo_eig_llama31_8b_lora_seed0/training_report.md |
| movie_elbo_eig_v2_student: adapter is LoRA r=32 on meta-llama/Llama-3.1-8B-Instruct | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/elbo_eig_v2_llama31_8b_lora_seed0/adapter_final (r=32, base meta-llama/Llama-3.1-8B-Instruct) |
| movie_elbo_eig_v2_student: adapter hash file verifies | PASS | verified: fcff49af060d2be5… |
| movie_elbo_eig_v2_student: training report COMPLETE + format smoke PASS | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/elbo_eig_v2_llama31_8b_lora_seed0/training_report.md |
| Distinct adapters per student | PASS | {'circuit_elbo_eig_student': 'elbo_eig_llama31_8b_lora_seed0', 'movie_elbo_eig_v2_student': 'elbo_eig_v2_llama31_8b_lora_seed0'} |
| Same tokenizer for every condition (base == every student's training tokenizer) | PASS | vocab d88413ace7cb; 2 training tokenizers |
| Pad token as in training | PASS | </finetune_right_pad_id/> |
| Base checkpoint available locally | PASS | /path/to/home/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659 |
| Output directory unique | PASS | /path/to/REPO_ROOT/stage3/outputs/p0_word_official400_seed0 |
| Evaluator pytest (evaluation/official/tests) | PASS | 10 passed in 5.10s |
| Slurm script (batch partition, account, gpu count, offline env, no sbatch inside, driver call) | PASS | /path/to/REPO_ROOT/stage3/scripts/stage3_p0_word.sbatch (gpu:8) |
| sbatch NOT executed by this preflight | PASS | the human submits |

```text
READY FOR SBATCH
```

```text
Submit:  sbatch /path/to/REPO_ROOT/stage3/scripts/stage3_p0_word.sbatch
```
