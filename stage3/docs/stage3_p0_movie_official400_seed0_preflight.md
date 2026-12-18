# Stage-3 preflight: stage3_p0_movie_official400_seed0 (movie, s3 protocol)

Generated 2026-09-16T00:58:41-0500 on slogin-01 with /path/to/conda/envs/mtp_circuit_train/bin/python

| Check | Status | Detail |
|---|---|---|
| s3_protocol.py copy identical to the reference | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/evaluation/official_v2/s3_protocol.py |
| s3 unit tests | PASS | 6 passed in 0.02s |
| s3 regression on the stored Stage-2 outputs (this task: 0 mismatches) | PASS | records 11000, turns 110000, mismatches 0 (/path/to/REPO_ROOT/stage3/docs/s3_regression.md) |
| Evaluator imports (interactive_environment, s3_protocol, model_loader) | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/evaluation/official_v2 |
| Rows resolve (expected 400) | PASS | 400 rows |
| Official manifest file hash pinned | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/data/movie_recommendation/official_test_manifest.json |
| Prompt template hash pinned (v1: prompts) | PASS | 6a81e1a97d19e80c |
| Prompt template hash pinned (v2: prompts_v2) | PASS | d2e2469071e477e5 |
| Prompt template hash pinned (s3: prompts) | PASS | 6a81e1a97d19e80c |
| s3 uses the ordinary v1 prompt (D3) | PASS |  |
| Frozen list verifies: data/movie_recommendation/frozen/movie_pre_job_d_v1_sha256.txt | PASS | all files match |
| Frozen list verifies: data/movie_recommendation/frozen/movie_v2_sft_sha256.txt | PASS | all files match |
| Conditions declared, every condition under protocol s3 | PASS | {'base_s3': 's3', 'circuit_elbo_eig_student': 's3', 'word_elbo_eig_v2_student': 's3'} |
| s3 decoding budgets = plan section 5 ({'question_max_new_tokens': 256, 'final_max_new_tokens': 640}) | PASS | {'question_max_new_tokens': 256, 'final_max_new_tokens': 640} |
| One greedy decoding config (do_sample false, 1 beam, batch 1, bf16, sdpa, seed 0) | PASS |  |
| circuit_elbo_eig_student: adapter is LoRA r=32 on meta-llama/Llama-3.1-8B-Instruct | PASS | /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/outputs/stage2_circuit/elbo_eig_llama31_8b_lora_seed0/adapter_final (r=32, base meta-llama/Llama-3.1-8B-Instruct) |
| circuit_elbo_eig_student: adapter hash file verifies | PASS | verified: 1ef3b782b229b588… |
| circuit_elbo_eig_student: training report COMPLETE + format smoke PASS | PASS | /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/outputs/stage2_circuit/elbo_eig_llama31_8b_lora_seed0/training_report.md |
| word_elbo_eig_v2_student: adapter is LoRA r=32 on meta-llama/Llama-3.1-8B-Instruct | PASS | /path/to/REPO_ROOT/stage2/word/hpc_bundle_word/outputs/stage2_word/elbo_eig_v2_llama31_8b_lora_seed0/adapter_final (r=32, base meta-llama/Llama-3.1-8B-Instruct) |
| word_elbo_eig_v2_student: adapter hash file verifies | PASS | verified: c97bfbc30418f35b… |
| word_elbo_eig_v2_student: training report COMPLETE + format smoke PASS | PASS | /path/to/REPO_ROOT/stage2/word/hpc_bundle_word/outputs/stage2_word/elbo_eig_v2_llama31_8b_lora_seed0/training_report.md |
| Distinct adapters per student | PASS | {'circuit_elbo_eig_student': 'elbo_eig_llama31_8b_lora_seed0', 'word_elbo_eig_v2_student': 'elbo_eig_v2_llama31_8b_lora_seed0'} |
| Same tokenizer for every condition (base == every student's training tokenizer) | PASS | vocab d88413ace7cb; 2 training tokenizers |
| Pad token as in training | PASS | </finetune_right_pad_id/> |
| Base checkpoint available locally | PASS | /path/to/home/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659 |
| Output directory unique | PASS | /path/to/REPO_ROOT/stage3/outputs/p0_movie_official400_seed0 |
| Evaluator pytest (evaluation/official_v2/tests) | PASS | 11 passed in 47.33s |
| Slurm script (batch partition, account, gpu count, offline env, no sbatch inside, driver call) | PASS | /path/to/REPO_ROOT/stage3/scripts/stage3_p0_movie.sbatch (gpu:8) |
| sbatch NOT executed by this preflight | PASS | the human submits |

```text
READY FOR SBATCH
```

```text
Submit:  sbatch /path/to/REPO_ROOT/stage3/scripts/stage3_p0_movie.sbatch
```
