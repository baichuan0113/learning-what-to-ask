# Rebuttal / revision experiments (November 2026)

Additional experiments run for the paper revision, on top of the frozen Stage-2 bundles (nothing frozen was modified; new
configs, datasets and output directories only). All analyses are CPU-only re-reads of the per-episode evaluation files.

## 1. Backbone × format × seed replicates

Question: do the Stage-2 findings hold for another seed and other backbones? Grid per task: Llama-3.1-8B-Instruct seed 1,
Qwen3-8B seed 0, Llama-3.2-3B-Instruct seed 0, each trained on the ELBO+EIG teacher in both target formats (A = action-only
v1, B = belief-scratchpad v2) and evaluated with the base model on the shared first N official rows.

| file | role |
|---|---|
| `make_configs.py` | writes the training + evaluation configs into the bundles from the frozen seed-0 configs; asserts that only `CHANGED_KEYS` (seed, backbone, names, paths) differ, so the recipe is identical by construction; writes `plan_<task>.yaml` |
| `make_movie_scripts.py` | renders the per-config movie sbatch files (`scripts/generated/`) because the movie preflights inspect the script text |
| `submit.py` | submits one task's plan in dependency order (trainings → evaluation with `--dependency=afterok`), appends to `jobs.json` |
| `scripts/rebuttal_{train,eval}_<task>.sbatch`, `rebuttal_finish_circuit.sbatch` | generic job templates; `rebuttal_compare_backbones.sbatch` runs the analysis |
| `accept_evaluator_code_update.py` | records an allow-listed evaluator-code hash change (position-based sharding patch) in existing output dirs so resumes are accepted |
| `compare_backbones.py` → `results/compare_<task>.{md,json}` | per-cell metric with 95 % CI, paired B − A and student − base differences (episode bootstrap 10,000, exact McNemar), truncation / parse-failure rates |

## 2. Token-matched uninformative-belief control (circuit)

Does the belief-scratchpad gain come from the belief *content* or from the format / extra supervised tokens?
`make_control_dataset_circuit.py` rewrites the Exact-Bayes+EIG v2 dataset with every `<belief>` body replaced by the
maximum-entropy line (token count asserted equal per assistant message), freezes it as `circuit_sft_v2_control_uninfbelief`;
the student is trained with `training/configs/exact_bayes_eig_v2_uninfbelief_llama31_8b_lora_seed0.yaml` and evaluated with
`evaluation/official_v2/configs/control_official300_uninfbelief_seed0.yaml`. `analyze_control_circuit.py` →
`results/control_uninfbelief_circuit.{md,json}` (paired against the action-only student, the scratchpad student and the base).

## 3. Deterministic tie-break teacher (circuit)

The exact-Bayes teacher breaks EIG ties at random; `hpc_bundle/teacher_tiebreak.py` breaks them by lowest index.
`freeze_tiebreak.py` freezes the resulting action-only dataset (`circuit_sft_v1_tiebreak`), `tiebreak_teacher_report.py`
compares the two teachers by exact replay, the student is trained with `exact_bayes_eig_lowidx_llama31_8b_lora_seed0.yaml`
and evaluated with `tiebreak_official300_seed0.yaml`; `analyze_tiebreak_circuit.py` → `results/tiebreak_circuit.{md,json}`.

## 4. Word Guess re-decoding diagnostic

`analyze_word_redecode.py` → `results/word_seed1_redecode_paired.{md,json}`: paired statistics for the seed-1 scratchpad
student whose single failing vocabulary is recovered by the constrained-decoding re-run
(`hpc_bundle_word/evaluation/official/diagnostics/constrained_attempt_rerun.py`, `scripts/rebuttal_word_constrained.sbatch`).

`offload_checkpoints_20261110.sh` moved finished optimizer states out of the home quota; `jobs.json` is the record of every
Slurm submission of this phase.
