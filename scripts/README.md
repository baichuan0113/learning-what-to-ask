# `scripts/` — one symlink per Slurm job

Every experiment was submitted as `sbatch ~/paper_distilliation/scripts/<job>.sbatch`. The sbatch files themselves live next
to the code they run (so each bundle stays self-contained); this directory only holds relative symlinks to them, in the
order they were used:

| prefix | target | jobs |
|---|---|---|
| `stage2_circuit_pre_job_d` | `stage2/circuit/scripts/` | CPU data pipeline (bank → traces → SFT → freeze) |
| `stage2_circuit_train_*` | `stage2/circuit/scripts/` | D1-D3: ELBO+EIG / ELBO+Random / Exact-Bayes+EIG students (action-only) |
| `stage2_circuit_eval_*` | `stage2/circuit/scripts/`, `hpc_bundle/eval_4cond/scripts/` | E1 (base vs ELBO+EIG), E4 (four conditions) on the official 300 rows |
| `stage2_circuit_70b_*`, `stage2_circuit_*_70b_distilled_*` | `hpc_bundle/teacher_70b/scripts/` | T70 roll-outs, S70 student, E70 evaluation |
| `stage2_circuit_v2_*`, `submit_circuit_v2_chain.sh` | `stage2/circuit/scripts/` | belief-scratchpad data, three v2 trainings, synthetic gate, official-300 (+ balanced resume) |
| `stage2_movie_*` | `stage2/movie/hpc_bundle_movie/scripts/` | pre-Job-D, five trainings (incl. 70B-teacher student), six-condition official-1000, read-out diagnostics, v2 compile / trainings / gates / official-1000 workers + finalize |
| `stage2_word_stage1_eval` | `stage2/word/scripts/` | Stage-1 Word Guess teacher evaluation (the Stage-2 word jobs are `stage2/word/hpc_bundle_word/collab/job*.sbatch`) |
| `rebuttal_*`, `reb_*` | `stage2/rebuttal/scripts/`, `scripts/generated/` | backbone / seed replicates, control analysis, tie-break, word constrained decoding |

Stage-3 jobs are launched directly from `stage3/scripts/` and `stage3/eig_criterion_transfer/scripts/`.

Each sbatch file: `#SBATCH` header (account, partition, GPUs, time) → `ENV=` conda environment → `cd` into the bundle →
preflight (`validate_training_setup.py` / `preflight_*.py`, must print READY) → the job command → post-checks / report.
Before using them on another cluster run `bash ../set_repo_root.sh --conda <conda> --account <account>` and adjust
`--partition` / `--gres` to your queue.
