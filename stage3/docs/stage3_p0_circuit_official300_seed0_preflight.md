# Stage-3 preflight: stage3_p0_circuit_official300_seed0 (circuit, s3 protocol)

Generated 2026-09-16T00:57:29-0500 on slogin-01 with /path/to/conda/envs/mtp_circuit_train/bin/python

| Check | Status | Detail |
|---|---|---|
| s3_protocol.py copy identical to the reference | PASS | /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/evaluation/s3_protocol.py |
| s3 unit tests | PASS | 6 passed in 0.02s |
| s3 regression on the stored Stage-2 outputs (this task: 0 mismatches) | PASS | records 2100, turns 37800, mismatches 0 (/path/to/REPO_ROOT/stage3/docs/s3_regression.md) |
| Evaluator imports (interactive_environment, s3_protocol, model_loader) | PASS | /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/evaluation |
| Rows resolve (expected 300) | PASS | 300 rows |
| Official manifest file hash pinned | PASS | /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/data/circuit_decoding/official_test_manifest.json |
| Prompt template hash pinned (prompts) | PASS | a598c05cd22700ee |
| Frozen list verifies: data/circuit_decoding/frozen/circuit_pre_job_d_v1_sha256.txt | PASS | all files match |
| Conditions declared, every condition under protocol s3 | PASS | {'base': 's3', 'movie_elbo_eig_v2_student': 's3', 'word_elbo_eig_v2_student': 's3'} |
| s3 decoding budgets = plan section 5 ({'query_max_new_tokens': 256, 'final_max_new_tokens': 128}) | PASS | {'query_max_new_tokens': 256, 'final_max_new_tokens': 128} |
| One greedy decoding config (do_sample false, 1 beam, batch 1, bf16, sdpa, seed 0) | PASS |  |
| movie_elbo_eig_v2_student: adapter is LoRA r=32 on meta-llama/Llama-3.1-8B-Instruct | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/elbo_eig_v2_llama31_8b_lora_seed0/adapter_final (r=32, base meta-llama/Llama-3.1-8B-Instruct) |
| movie_elbo_eig_v2_student: adapter hash file verifies | PASS | verified: fcff49af060d2be5… |
| movie_elbo_eig_v2_student: training report COMPLETE + format smoke PASS | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/elbo_eig_v2_llama31_8b_lora_seed0/training_report.md |
| word_elbo_eig_v2_student: adapter is LoRA r=32 on meta-llama/Llama-3.1-8B-Instruct | PASS | /path/to/REPO_ROOT/stage2/word/hpc_bundle_word/outputs/stage2_word/elbo_eig_v2_llama31_8b_lora_seed0/adapter_final (r=32, base meta-llama/Llama-3.1-8B-Instruct) |
| word_elbo_eig_v2_student: adapter hash file verifies | PASS | verified: c97bfbc30418f35b… |
| word_elbo_eig_v2_student: training report COMPLETE + format smoke PASS | PASS | /path/to/REPO_ROOT/stage2/word/hpc_bundle_word/outputs/stage2_word/elbo_eig_v2_llama31_8b_lora_seed0/training_report.md |
| Distinct adapters per student | PASS | {'movie_elbo_eig_v2_student': 'elbo_eig_v2_llama31_8b_lora_seed0', 'word_elbo_eig_v2_student': 'elbo_eig_v2_llama31_8b_lora_seed0'} |
| Same tokenizer for every condition (base == every student's training tokenizer) | PASS | vocab d88413ace7cb; 2 training tokenizers |
| Pad token as in training | PASS | </finetune_right_pad_id/> |
| Base checkpoint available locally | PASS | /path/to/home/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659 |
| Output directory unique | PASS | /path/to/REPO_ROOT/stage3/outputs/p0_circuit_official300_seed0 |
| Evaluator pytest (evaluation/tests) | PASS | 32 passed in 18.63s |
| Slurm script (batch partition, account, gpu count, offline env, no sbatch inside, driver call) | PASS | /path/to/REPO_ROOT/stage3/scripts/stage3_p0_circuit.sbatch (gpu:3) |
| sbatch NOT executed by this preflight | PASS | the human submits |

```text
READY FOR SBATCH
```

```text
Submit:  sbatch /path/to/REPO_ROOT/stage3/scripts/stage3_p0_circuit.sbatch
```
