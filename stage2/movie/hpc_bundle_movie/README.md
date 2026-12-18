# Movie Recommendation — self-contained HPC bundle

Everything for the Stage-2 work on the MTP movie-recommendation task, in one
directory: the Stage-1 method code, its results, the frozen official test set,
and the related documents.  No file outside this directory is referenced and
nothing needs internet (the official rows are read from
`data/movie_recommendation/official_test_manifest.json`; set `MTP_OFFLINE=1`
to force that on compute nodes).

## The Stage-1 method (see docs/stage1_movie_summary.md)

Hidden state theta* = 8-dim linear preference weights on the grid {0.0,...,0.9}^8;
20 seen movies are queried pairwise (10 questions in the benchmark, 5 in the
ablation), the recommendation is scored on 40 unseen movies (top-1 accuracy).
Teacher = tau-aware range-constrained mean-field Gaussian ELBO + EIG
(`constrained_elbo.py`, run through `mtp_validation.py --tau-aware`);
baselines = same posterior with random / uncertainty query selection; oracle =
discrete Bayes + EIG over 200k grid particles.  Headline (10 turns, 1,000
episodes): ELBO+EIG 0.42, Random 0.34, Uncertainty 0.42, oracle 0.51.

## Contents

| path | role |
|---|---|
| `latent_pref/` | inference package: `MeanFieldGaussian`, `LatentPreferenceModel`, likelihoods, EIG (`active.py`); the text modules (embeddings/generation/user_simulator/system) need `transformers` and are optional |
| `run_experiment.py` | Stage-1 harness: episode tensors, simulated user (tau = 0.1), metrics, EIG query selection |
| `constrained_elbo.py` | the teacher posterior: theta = 0.9*sigmoid(z), sequential ELBO, tau-aware likelihood |
| `mtp_validation.py` | entry point for the four models; `--tau-aware --turns 10|5`; records every interaction |
| `official_test_manifest_movie.py` | freezes the 1,000 official rows with hashes (already done: see data/) |
| `data/movie_recommendation/official_test_manifest.json` | the frozen rows: preference vectors, movie names, attribute scores, attribute names |
| `results/` | `results_mtp_tau.json` (10-turn headline), `results_mtp_tau_5turns.json` (5-turn, with interactions), `results_mtp.json` (original N(0,I) ELBO + the oracle rows), `results_mtp_constrained.json` (range-constrained, tau=1), run logs |
| `docs/` | Stage-1 report, research plan (LaTeX), earlier-experiment docs, training/baseline notes, and the circuit Stage-2 plan, summary and pre-Job-D plan as the template for the movie Stage 2 |
| `earlier_experiment/` | the June 150-user experiment (results JSON, figure code, figures) |
| `evaluation/` | the baseline-comparison round (GBS oracle, competitors, PABBO); reference only, its scripts are not wired into this bundle |

## Dependencies

numpy, torch (CPU is enough), and optionally datasets (re-download), matplotlib
(figures), transformers (only for the text-embedding path of `latent_pref`).

## Entry point of the Stage-1 method

    python mtp_validation.py --tau-aware --turns 10 --workers 8 --out results_mtp_tau.json

reproduces `results/results_mtp_tau.json` for the three ELBO rows (the oracle
rows come from `results_mtp.json`; add `oracle` to `--models` to re-run it,
about an hour on 8 cores).

## Stage 2 (distillation pipeline, added 2026-09-12; plan `../stepbystep/stage2_movie_recommendation_full_pipeline_plan.md`)

Mirrors `stage2/circuit/hpc_bundle/` job for job.  Job M-A (pre-Job-D, CPU, Slurm 523396) runs `run_pre_job_d_pipeline.sh` phases A–K:

| file | role |
|---|---|
| `movie_task.py` | task constants, official-manifest access + exclusions, utility / Success@10 (tie-aware) / norm rank / regret, Stage-1 episode tensors |
| `movie_generator.py`, `validate_episode.py`, `report_episode_bank.py`, `generate_episode_bank.py` | calibrated synthetic bank (220 sets × 20 users), validation, official-comparison report with tolerances |
| `movie_environment.py` | the Stage-2 user (paper protocol: Yes / No / No Preference; Bradley–Terry kept for the regression check) |
| `teacher_adapter.py` | the four Stage-1 teachers behind one interface; enforces θ = 0.9·σ(z), τ = 0.1 for the ELBO teachers |
| `particle_eig_diagnostics.py` | reference-posterior (200k grid particles) EIG optimality / regret / identified-mass diagnostics |
| `master_trace_schema.py`, `generate_master_traces.py`, `validate_master_traces.py`, `report_master_traces.py` | Master Traces (`movie_master_trace_v1`), rollout driver (all teachers per row, resumable), QC, report |
| `stage1_regression.py` | Stage-1 replay (Bradley–Terry) + 10-turn top-1 match + deterministic-user teacher reference on the official 1 000 rows |
| `prompts/`, `sft_format.py` | frozen prompt template (sha256-pinned) and the canonical question / recommendation serialisation + parsers |
| `compile_sft_dataset.py`, `validate_sft_dataset.py`, `report_sft_dataset.py`, `freeze_pre_job_d.py`, `pre_job_d_report.py` | Action-only SFT (`movie_sft_v1`), QC, token report, freeze v1, readiness report |
| `training/` | Job M-D: LoRA SFT of Llama-3.1-8B-Instruct (circuit D1 recipe, max_seq_length 4096), configs per teacher |
| `evaluation/official/` | Job M-E: frozen six-condition official-1000 evaluator, paired comparisons, report |
| `teacher_70b/` | Jobs M-T70 / M-S70: Llama-3.1-70B-Instruct teacher (vLLM, exact legal-string trie), 70B SFT, freeze; `preflight_t70.py`, `submit_pipeline.sh`, `tests/` (18 CPU tests, env `mtp_circuit_train`), README inside |
| `scripts/` | one sbatch per job -- M-A `stage2_movie_pre_job_d`, M-T70 `stage2_movie_70b_teacher_data`, M-S70 `stage2_movie_70b_sft_compile`, M-D1..D5 `stage2_movie_train_<teacher>_llama31_8b`, M-E `stage2_movie_eval_6cond_official1000` (symlinked from `~/paper_distilliation/scripts/`); `run_manifest.json` records submitted job ids |
| `tests/` | CPU test-suite (`MTP_OFFLINE=1 python -m pytest tests -q -p no:cacheprovider`, env `mtp_circuit`) |
| `data/movie_recommendation/` | `official_test_manifest.json`, `episode_bank_{debug,pilot,main}/`, `teacher_reference/`, `master_traces*/`, `sft/`, `frozen/` |
| `outputs/stage2_movie/`, `logs/`, `docs/` | adapters + evaluation runs (immutable once complete), Slurm logs, preflight / readiness reports |

