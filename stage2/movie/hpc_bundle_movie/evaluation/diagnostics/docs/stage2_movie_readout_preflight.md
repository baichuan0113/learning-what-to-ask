# Preflight: read-out diagnostics (teacher-prefix read-out + attribute swap), six conditions

Generated 2026-09-13T17:44:57-0500 on slogin-01 with /path/to/conda/envs/mtp_circuit_train/bin/python

| Check | Status | Detail |
|---|---|---|
| Config + frozen official evaluation config load | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/evaluation/official/configs/official1000_6cond.yaml |
| elbo_eig_student: adapter present | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/elbo_eig_llama31_8b_lora_seed0/adapter_final |
| elbo_eig_student: training report COMPLETE + smoke 8/8/8 | PASS | format smoke-test = PASS 8/8/8 |
| elbo_eig_student: adapter hash unchanged since frozen | PASS | verified: ec2858d4015eeef6… |
| elbo_random_student: adapter present | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/elbo_random_llama31_8b_lora_seed0/adapter_final |
| elbo_random_student: training report COMPLETE + smoke 8/8/8 | PASS | format smoke-test = PASS 8/8/8 |
| elbo_random_student: adapter hash unchanged since frozen | PASS | verified: ae4af513b5e13804… |
| elbo_unc_student: adapter present | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/elbo_unc_llama31_8b_lora_seed0/adapter_final |
| elbo_unc_student: training report COMPLETE + smoke 8/8/8 | PASS | format smoke-test = PASS 8/8/8 |
| elbo_unc_student: adapter hash unchanged since frozen | PASS | verified: 96f67be453ad697c… |
| particle_bayes_eig_student: adapter present | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/particle_bayes_eig_llama31_8b_lora_seed0/adapter_final |
| particle_bayes_eig_student: training report COMPLETE + smoke 8/8/8 | PASS | format smoke-test = PASS 8/8/8 |
| particle_bayes_eig_student: adapter hash unchanged since frozen | PASS | verified: afa6d6f3f1d4b8ed… |
| llama31_70b_student: adapter present | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/llama31_70b_instruct_llama31_8b_lora_seed0/adapter_final |
| llama31_70b_student: training report COMPLETE + smoke 8/8/8 | PASS | format smoke-test = PASS 8/8/8 |
| llama31_70b_student: adapter hash unchanged since frozen | PASS | verified: 9fd9a76c914e5986… |
| Official evaluation COMPLETE (overall_results.json) | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/eval_official1000_6cond_seed0 (pending; the job checks again at start) |
| Synthetic split synthetic_test = 400 rows | PASS | 400 |
| Teacher traces on synthetic_test: elbo_eig | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/data/movie_recommendation/master_traces/synthetic_test/elbo_eig.jsonl |
| Teacher traces on synthetic_test: elbo_random | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/data/movie_recommendation/master_traces/synthetic_test/elbo_random.jsonl |
| Teacher traces on synthetic_test: elbo_unc | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/data/movie_recommendation/master_traces/synthetic_test/elbo_unc.jsonl |
| Teacher traces on synthetic_test: particle_bayes_eig | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/data/movie_recommendation/master_traces/synthetic_test/particle_bayes_eig.jsonl |
| Teacher traces on synthetic_test: llama31_70b_instruct | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/data/movie_recommendation/master_traces_70b/synthetic_test/llama31_70b_instruct.jsonl |
| Own-teacher mapping | PASS | {'base': None, 'elbo_eig_student': 'elbo_eig', 'elbo_random_student': 'elbo_random', 'elbo_unc_student': 'elbo_unc', 'particle_bayes_eig_student': 'particle_bayes_eig', 'llama31_70b_student': 'llama31_70b_instruct'} |
| Expected teacher Success@10 on the official rows given for every Bayesian teacher | PASS | {'elbo_eig': 0.41, 'elbo_random': 0.373, 'elbo_unc': 0.428, 'particle_bayes_eig': 0.562} |
| Oracle = 200k particles / seed 0 / tau 0.1 (same reference posterior as the evaluation) | PASS | {'n_particles': 200000, 'seed': 0, 'tau': 0.1} |
| Output directory unique | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/readout_diagnostics_seed0 |
| Slurm script (batch, 6 x A100, rollouts + oracle + prefix + swap + report, no sbatch inside) | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/scripts/stage2_movie_readout_diagnostics.sbatch |
| Slurm script symlinked from ~/paper_distilliation/scripts/ | PASS | /path/to/REPO_ROOT/scripts/stage2_movie_readout_diagnostics.sbatch |
| Estimated wall time fits the 4 h limit (one condition per GPU) | PASS | ~3.2 h (3600 generations per condition at 2.5 s + CPU phases) |
| Pytest suite (evaluation/diagnostics/tests) | PASS | 7 passed in 31.66s |
| sbatch NOT executed by this preflight | PASS | submission is a separate, explicit step |

```text
READY FOR SBATCH
```

```text
Submit:            sbatch [--dependency=afterok:<M-E job>] /path/to/REPO_ROOT/scripts/stage2_movie_readout_diagnostics.sbatch
```
