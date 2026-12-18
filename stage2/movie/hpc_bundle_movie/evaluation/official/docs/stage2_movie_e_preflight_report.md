# Preflight: Job M-E official-1000, six conditions (Base / ELBO+EIG / ELBO+Random / ELBO+Uncertainty / Particle-Bayes+EIG / 70B-distilled)

Generated 2026-09-13T09:39:34-0500 on slogin-01 with /path/to/conda/envs/mtp_circuit_train/bin/python

| Check | Status | Detail |
|---|---|---|
| Official manifest resolves to exactly 1000 rows | PASS | 1000 rows, 7 with a tied optimum |
| Official manifest file hash | PASS | 41c5a8172ae86ed3b3f1c02532ba38cc091b42f0e383924868f5dadf0ae6a17b |
| Prompt template hash (same evaluation prompt for every condition) | PASS | 6a81e1a97d19e80c1c1db0b4f9027388ce75047e5905345d82fe9e858fefff68 |
| Frozen v1 hash list (manifest, prompts, parser code, SFT datasets) | PASS | all 72 files match |
| Base checkpoint available locally | PASS | /path/to/home/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659 |
| Conditions = base + five students (base first) | PASS | ['base', 'elbo_eig_student', 'elbo_random_student', 'elbo_unc_student', 'particle_bayes_eig_student', 'llama31_70b_student'] |
| Base has no adapter | PASS | condition 'base' -> no adapter |
| elbo_eig_student: adapter present, LoRA r=32 on meta-llama/Llama-3.1-8B-Instruct | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/elbo_eig_llama31_8b_lora_seed0/adapter_final |
| elbo_eig_student: training report COMPLETE + format smoke 8/8/8 | PASS | format smoke-test = PASS 8/8/8 |
| elbo_eig_student: adapter hash frozen (adapter_final_sha256.txt) | PASS | verified: ec2858d4015eeef6… |
| elbo_random_student: adapter present, LoRA r=32 on meta-llama/Llama-3.1-8B-Instruct | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/elbo_random_llama31_8b_lora_seed0/adapter_final |
| elbo_random_student: training report COMPLETE + format smoke 8/8/8 | PASS | format smoke-test = PASS 8/8/8 |
| elbo_random_student: adapter hash frozen (adapter_final_sha256.txt) | PASS | verified: ae4af513b5e13804… |
| elbo_unc_student: adapter present, LoRA r=32 on meta-llama/Llama-3.1-8B-Instruct | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/elbo_unc_llama31_8b_lora_seed0/adapter_final |
| elbo_unc_student: training report COMPLETE + format smoke 8/8/8 | PASS | format smoke-test = PASS 8/8/8 |
| elbo_unc_student: adapter hash frozen (adapter_final_sha256.txt) | PASS | verified: 96f67be453ad697c… |
| particle_bayes_eig_student: adapter present, LoRA r=32 on meta-llama/Llama-3.1-8B-Instruct | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/particle_bayes_eig_llama31_8b_lora_seed0/adapter_final |
| particle_bayes_eig_student: training report COMPLETE + format smoke 8/8/8 | PASS | format smoke-test = PASS 8/8/8 |
| particle_bayes_eig_student: adapter hash frozen (adapter_final_sha256.txt) | PASS | verified: afa6d6f3f1d4b8ed… |
| llama31_70b_student: adapter present, LoRA r=32 on meta-llama/Llama-3.1-8B-Instruct | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/llama31_70b_instruct_llama31_8b_lora_seed0/adapter_final |
| llama31_70b_student: training report COMPLETE + format smoke 8/8/8 | PASS | format smoke-test = PASS 8/8/8 |
| llama31_70b_student: adapter hash frozen (adapter_final_sha256.txt) | PASS | verified: 9fd9a76c914e5986… |
| Same tokenizer for every condition (base == every student's training tokenizer) | PASS | vocab d88413ace7cb template e10ca381b1cc; 5/5 training tokenizers loaded |
| Pad token as in training | PASS | </finetune_right_pad_id/> |
| One greedy decoding config for all conditions (question 48 / final 32, bf16, sdpa) | PASS | question 48 / final 32 new tokens, bfloat16, sdpa |
| Question budget = 10 | PASS | 10 questions + 1 final recommendation |
| D1 user model (deterministic, no_preference_eps 0.0) | PASS | deterministic, eps=0.0 |
| Invalid/repeated policy frozen (same for all conditions) | PASS | consume turn, 'Invalid question.', no answer, no repair, no retry; repeated pair consumed + answered consistently |
| Reference-posterior diagnostics config (200000 particles, seed 0, tau 0.1) | PASS | {'n_particles': 200000, 'seed': 0, 'tau': 0.1} |
| Smoke rows = 4, bootstrap 10000 resamples seed 0 | PASS |  |
| Same scorer + diagnostics for every condition (single evaluator module) | PASS | evaluation/official/evaluate_official_movie.py: score_final + particle_eig_diagnostics.diagnose, condition-independent |
| Pytest suite (evaluation/official/tests) | PASS | 29 passed in 60.28s (0:01:00) |
| Output directory unique | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/eval_official1000_6cond_seed0 |
| Slurm script (batch, 6 x A100, 10 h, smoke x6 then full x6 one per GPU, compare + report, no sbatch inside) | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/scripts/stage2_movie_eval_6cond_official1000.sbatch |
| Slurm script symlinked from ~/paper_distilliation/scripts/ | PASS | /path/to/REPO_ROOT/scripts/stage2_movie_eval_6cond_official1000.sbatch |
| Estimated wall time fits the 10 h limit (six conditions in parallel, one per GPU) | PASS | ~5.8 h (1000 x 20 s + smoke + model loads / compare); the job re-measures the rate in the smoke and aborts if the projection exceeds the allocation; resumable per episode on timeout |
| sbatch NOT executed by this preflight | PASS | submission is a separate, explicit step |

```text
READY FOR SBATCH
```

```text
Config:            /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/evaluation/official/configs/official1000_6cond.yaml
Slurm script:      /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/scripts/stage2_movie_eval_6cond_official1000.sbatch
Output directory:  /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/eval_official1000_6cond_seed0
Preflight report:  /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/evaluation/official/docs/stage2_movie_e_preflight_report.md

Submit:            sbatch /path/to/REPO_ROOT/scripts/stage2_movie_eval_6cond_official1000.sbatch
```
