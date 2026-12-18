# Preflight: movie_v2_gate2_synthetic200_seed0 (v2 evaluator)

Generated 2026-09-14T13:40:30-0500 on slogin-02 with /path/to/conda/envs/mtp_circuit_train/bin/python

| Check | Status | Detail |
|---|---|---|
| Rows resolve (synthetic_test, expected 200) | PASS | 200 rows, 0 with a tied optimum, source episode_bank_main/synthetic_test |
| Official manifest file hash | PASS | 41c5a8172ae86ed3b3f1c02532ba38cc091b42f0e383924868f5dadf0ae6a17b |
| Rows are not the official rows unless declared so | PASS | {'source': 'synthetic_test', 'bank_dir': 'data/movie_recommendation/episode_bank_main', 'limit': 200} |
| Prompt template hash pinned (v1: prompts) | PASS | 6a81e1a97d19e80c1c1db0b4f9027388ce75047e5905345d82fe9e858fefff68 |
| Prompt template hash pinned (v2: prompts_v2) | PASS | d2e2469071e477e5300e9f405b38b79930d415a3a1487f9537b8b1c5d4736cc8 |
| v1 and v2 prompt templates differ | PASS |  |
| Frozen list verifies: data/movie_recommendation/frozen/movie_pre_job_d_v1_sha256.txt | PASS | all 72 files match |
| Frozen list verifies: data/movie_recommendation/frozen/movie_v2_sft_sha256.txt | PASS | all 33 files match |
| Base checkpoint available locally | PASS | /path/to/home/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659 |
| Conditions + protocols declared | PASS | {'elbo_random_student_v2': 'v2', 'elbo_unc_student_v2': 'v2', 'particle_bayes_eig_student_v2': 'v2', 'elbo_random_student': 'v1', 'elbo_unc_student': 'v1', 'particle_bayes_eig_student': 'v1'} |
| elbo_random_student_v2: adapter present, LoRA r=32 on meta-llama/Llama-3.1-8B-Instruct | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/elbo_random_v2_llama31_8b_lora_seed0/adapter_final |
| elbo_random_student_v2: training report COMPLETE + format smoke 8/8/8 | PASS | format smoke-test = PASS 8/8/8 |
| elbo_random_student_v2: adapter hash frozen (adapter_final_sha256.txt) | PASS | verified: a28c10469d12670a… |
| elbo_unc_student_v2: adapter present, LoRA r=32 on meta-llama/Llama-3.1-8B-Instruct | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/elbo_unc_v2_llama31_8b_lora_seed0/adapter_final |
| elbo_unc_student_v2: training report COMPLETE + format smoke 8/8/8 | PASS | format smoke-test = PASS 8/8/8 |
| elbo_unc_student_v2: adapter hash frozen (adapter_final_sha256.txt) | PASS | verified: 18912d5f5c3e189c… |
| particle_bayes_eig_student_v2: adapter present, LoRA r=32 on meta-llama/Llama-3.1-8B-Instruct | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/particle_bayes_eig_v2_llama31_8b_lora_seed0/adapter_final |
| particle_bayes_eig_student_v2: training report COMPLETE + format smoke 8/8/8 | PASS | format smoke-test = PASS 8/8/8 |
| particle_bayes_eig_student_v2: adapter hash frozen (adapter_final_sha256.txt) | PASS | verified: f4eb96b56229abfc… |
| elbo_random_student: adapter present, LoRA r=32 on meta-llama/Llama-3.1-8B-Instruct | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/elbo_random_llama31_8b_lora_seed0/adapter_final |
| elbo_random_student: training report COMPLETE + format smoke 8/8/8 | PASS | format smoke-test = PASS 8/8/8 |
| elbo_random_student: adapter hash frozen (adapter_final_sha256.txt) | PASS | verified: ae4af513b5e13804… |
| elbo_unc_student: adapter present, LoRA r=32 on meta-llama/Llama-3.1-8B-Instruct | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/elbo_unc_llama31_8b_lora_seed0/adapter_final |
| elbo_unc_student: training report COMPLETE + format smoke 8/8/8 | PASS | format smoke-test = PASS 8/8/8 |
| elbo_unc_student: adapter hash frozen (adapter_final_sha256.txt) | PASS | verified: 96f67be453ad697c… |
| particle_bayes_eig_student: adapter present, LoRA r=32 on meta-llama/Llama-3.1-8B-Instruct | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/particle_bayes_eig_llama31_8b_lora_seed0/adapter_final |
| particle_bayes_eig_student: training report COMPLETE + format smoke 8/8/8 | PASS | format smoke-test = PASS 8/8/8 |
| particle_bayes_eig_student: adapter hash frozen (adapter_final_sha256.txt) | PASS | verified: afa6d6f3f1d4b8ed… |
| Distinct adapters per student | PASS | {'elbo_random_student_v2': '/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/elbo_random_v2_llama31_8b_lora_seed0/adapter_final', 'elbo_unc_student_v2': '/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/elbo_unc_v2_llama31_8b_lora_seed0/adapter_final', 'particle_bayes_eig_student_v2': '/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/particle_bayes_eig_v2_llama31_8b_lora_seed0/adapter_final', 'elbo_random_student': '/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/elbo_random_llama31_8b_lora_seed0/adapter_final', 'elbo_unc_student': '/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/elbo_unc_llama31_8b_lora_seed0/adapter_final', 'particle_bayes_eig_student': '/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/particle_bayes_eig_llama31_8b_lora_seed0/adapter_final'} |
| Same tokenizer for every condition (base == every trained student's training tokenizer) | PASS | vocab d88413ace7cb; 6 training tokenizers loaded |
| Pad token as in training | PASS | <|finetune_right_pad_id|> |
| One greedy decoding config; budgets v1 48/32, v2 96/640, bf16, sdpa, batch 1 | PASS | {'v1': {'question_max_new_tokens': 48, 'final_max_new_tokens': 32}, 'v2': {'question_max_new_tokens': 96, 'final_max_new_tokens': 640}} |
| Question budget = 10 | PASS |  |
| D1 user model (deterministic, no_preference_eps 0.0) | PASS |  |
| Reference-posterior diagnostics (200000 particles, seed 0, tau 0.1) + belief tracking | PASS | {'n_particles': 200000, 'seed': 0, 'tau': 0.1, 'belief_tracking': True} |
| Smoke rows = 4, bootstrap 10000 resamples seed 0 | PASS |  |
| Gate rule declared (reference pairs v2 -> v1, min gain, min consistency) | PASS | {'reference_pairs': [['elbo_random_student_v2', 'elbo_random_student'], ['elbo_unc_student_v2', 'elbo_unc_student'], ['particle_bayes_eig_student_v2', 'particle_bayes_eig_student']], 'min_success_gain': 0.1, 'min_scores_consistency': 0.8} |
| Pytest suite (evaluation/official_v2/tests) | PASS | 9 passed in 36.13s |
| Output directory unique | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/v2_gate2_synthetic200_seed0 |
| Slurm script stage2_movie_v2_gate2_v2students.sbatch (worker: 3 conditions x 2 shard(s) = gpu:6, batch, no sbatch inside) | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/scripts/stage2_movie_v2_gate2_v2students.sbatch |
| Slurm script stage2_movie_v2_gate2_v2students.sbatch symlinked from ~/paper_distilliation/scripts/ | PASS | /path/to/REPO_ROOT/scripts/stage2_movie_v2_gate2_v2students.sbatch |
| Estimated wall time of stage2_movie_v2_gate2_v2students.sbatch fits the 6.0 h limit (2 shard(s) per condition) | PASS | ~4.0 h (200 rows x max 125.0 s / 2 shards + smoke/loads) |
| Slurm script stage2_movie_v2_gate2_v1students.sbatch (worker: 3 conditions x 1 shard(s) = gpu:3, batch, no sbatch inside) | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/scripts/stage2_movie_v2_gate2_v1students.sbatch |
| Slurm script stage2_movie_v2_gate2_v1students.sbatch symlinked from ~/paper_distilliation/scripts/ | PASS | /path/to/REPO_ROOT/scripts/stage2_movie_v2_gate2_v1students.sbatch |
| Estimated wall time of stage2_movie_v2_gate2_v1students.sbatch fits the 6.0 h limit (1 shard(s) per condition) | PASS | ~2.2 h (200 rows x max 30.0 s / 1 shards + smoke/loads) |
| Slurm script stage2_movie_v2_gate2_finalize.sbatch (finalizer: 6 conditions x 1 shard(s) = gpu:1, batch, no sbatch inside) | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/scripts/stage2_movie_v2_gate2_finalize.sbatch |
| Slurm script stage2_movie_v2_gate2_finalize.sbatch symlinked from ~/paper_distilliation/scripts/ | PASS | /path/to/REPO_ROOT/scripts/stage2_movie_v2_gate2_finalize.sbatch |
| sbatch NOT executed by this preflight | PASS | submission is a separate, explicit step |

```text
READY FOR SBATCH
```

```text
Submit:            sbatch [--dependency=afterok:<training job>] /path/to/REPO_ROOT/scripts/stage2_movie_v2_gate2_finalize.sbatch
```
