# Preflight: Job M-C2 (v2 belief-scratchpad SFT compile)

Generated 2026-09-13T21:30:43-0500 on slogin-01

| Check | Status | Detail |
|---|---|---|
| Frozen v1 set verifies (traces, prompts, parser code untouched) | PASS | all files match |
| prompts_v2 present, template hash != v1 | PASS | d2e2469071e477e5300e9f405b38b79930d415a3a1487f9537b8b1c5d4736cc8 |
| sft_format_v2.py compiles | PASS |  |
| compile_sft_dataset_v2.py compiles | PASS |  |
| validate_sft_dataset_v2.py compiles | PASS |  |
| report_sft_dataset_v2.py compiles | PASS |  |
| freeze_v2.py compiles | PASS |  |
| Four Bayesian teachers' traces carry theta_hat_by_turn (11 entries) | PASS | {'train/elbo_eig': 'belief ok', 'val/elbo_eig': 'belief ok', 'train/elbo_random': 'belief ok', 'val/elbo_random': 'belief ok', 'train/elbo_unc': 'belief ok', 'val/elbo_unc': 'belief ok', 'train/particle_bayes_eig': 'belief ok', 'val/particle_bayes_eig': 'belief ok'} |
| v2 frozen list does not exist yet | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/data/movie_recommendation/frozen/movie_v2_sft_sha256.txt |
| Output dir new: data/movie_recommendation/sft/movie_sft_v2 | PASS | data/movie_recommendation/sft/movie_sft_v2 |
| Output dir new: data/movie_recommendation/sft/movie_sft_v2a | PASS | data/movie_recommendation/sft/movie_sft_v2a |
| Compile sbatch (batch, CPU-only, compile x2 -> QC x2 -> report x2 -> freeze -> D2-1 preflight, no sbatch inside) | PASS | /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/scripts/stage2_movie_v2_sft_compile.sbatch |
| Compile sbatch symlinked from ~/paper_distilliation/scripts/ | PASS | /path/to/REPO_ROOT/scripts/stage2_movie_v2_sft_compile.sbatch |
| v2 training config + sbatch symlink exist (next job M-D2-1) | PASS | /path/to/REPO_ROOT/scripts/stage2_movie_train_elbo_eig_v2_llama31_8b.sbatch |
| Pytest tests/test_sft_v2.py | PASS | 7 passed in 111.71s (0:01:51) |
| Pytest training/tests (v1 behaviour unchanged after the protocol switch) | PASS | 32 passed in 15.23s |
| sbatch NOT executed by this preflight | PASS | submission is a separate, explicit step |

```text
READY FOR SBATCH
```

```text
Submit:            sbatch /path/to/REPO_ROOT/scripts/stage2_movie_v2_sft_compile.sbatch
Then (afterok):    sbatch --dependency=afterok:<M-C2> /path/to/REPO_ROOT/scripts/stage2_movie_train_elbo_eig_v2_llama31_8b.sbatch
```
