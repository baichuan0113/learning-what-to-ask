# Learning What to Ask and What to Believe: Distilling a Variational Bayesian Agent into Language Models

Code release for the paper *Learning What to Ask and What to Believe: Distilling a Variational Bayesian Agent into Language Models*.

Interactive tasks such as eliciting a user's preferences or diagnosing a hidden mechanism require an agent to track its
uncertainty over a latent state, ask informative questions and act on the answers. Language models have no explicit
mechanism for this; Bayesian information seeking provides one through posterior inference and expected information gain
(EIG). This repository contains everything needed to reproduce the study that distils such an agent into an 8B language model:

* **Teachers** — lightweight Bayesian agents with a sequential variational (ELBO) belief and EIG query selection, plus the
  exact / particle Bayesian references and the ablation teachers (random or uncertainty-driven querying) for three task
  families of the Multi-Turn Puzzles (MTP) benchmark: **Circuit Decoding**, **Movie Recommendation** and **Word Guess**.
* **Synthetic interaction pipeline** — calibrated episode banks disjoint from the benchmark, teacher roll-outs ("master
  traces"), compilation into supervised fine-tuning (SFT) dialogues in two target formats (action-only and
  belief-scratchpad), quality control and sha256 freezing of every input a later job reads.
* **Student training** — LoRA SFT of `meta-llama/Llama-3.1-8B-Instruct` (and, for the robustness study, Qwen3-8B and
  Llama-3.2-3B) with deterministic assistant-only loss masking.
* **Frozen evaluators** — one interactive evaluator per task that plays the benchmark's official episodes with the base
  model and every student under identical prompts, with paired statistics (episode bootstrap, McNemar, Wilcoxon).
* **Controls and follow-ups** — a 70B language-model teacher (Llama-3.1-70B-Instruct behind a legal-action trie),
  leave-one-task-out cross-task transfer (Stage 3), a token-matched uninformative-belief control, a deterministic
  tie-break teacher, and backbone / seed replicates.

## Headline results (official MTP episodes, one evaluator per task)

| Task | Metric | Base 8B | Student ← ELBO+EIG | ELBO+EIG teacher | Student ← exact / particle Bayes+EIG | Reference teacher |
|---|---|---|---|---|---|---|
| Circuit Decoding (300 episodes) | Success@18 ↑ | 0.000 | **0.927** | 1.000 | **0.840** | 1.000 |
| Movie Recommendation (1,000 episodes) | Success@10 ↑ | 0.032 | **0.345** | 0.410 | **0.409** | 0.562 |
| Word Guess (400 episodes) | mean attempts ↓ | 31.97 | **3.37** | 2.29 | **3.10** | 2.29 |
| Word Guess | Success@3 ↑ | 0.060 | **0.917** | 1.000 | **0.917** | 1.000 |

The student rows are the belief-scratchpad students (circuit, word) and the v2 students (movie); the action-only
counterparts, the random-query ablations, the 70B-teacher student, the control experiments and all paired statistics are in
the per-task reports under `*/docs/` and in the rebuttal tables (`stage2/rebuttal/results/`).

## How the code is organised

The layout is the one the experiments were run in, so every relative path inside the code, the configs and the Slurm scripts
is still valid. Each task lives in a **self-contained bundle**: all of its code, prompts, configs, tests and documentation sit
under one directory, and every job is launched from that directory.

```text
.
├── README.md                      this file
├── set_repo_root.sh               one-shot helper: replaces the /path/to/REPO_ROOT placeholder with your clone's path
├── scripts/                       one symlink per Slurm job (the originals live inside the bundles); sbatch scripts/<job>.sbatch
│
├── stage2/circuit/                Circuit Decoding
│   ├── README.md                  index of the circuit study: jobs, Slurm ids, results
│   ├── hpc_bundle/                THE bundle (see "Anatomy of a bundle" below)
│   └── scripts/                   the circuit sbatch files (pre-Job-D data pipeline, D1-D3 training, E evaluations, v2 chain)
├── stage2/movie/                  Movie Recommendation
│   ├── README.md                  index
│   ├── hpc_bundle_movie/          the bundle (+ Stage-1 teacher code: latent_pref/, constrained_elbo.py, mtp_validation.py)
│   ├── official_test_manifest_movie.py   builder of the frozen 1,000-row official manifest
│   └── build_hpc_bundle_movie.py  how the bundle was assembled from the research repo (do not re-run)
├── stage2/word/                   Word Guess
│   ├── README.md                  index
│   ├── hpc_bundle_word/           the bundle (relocatable; collab/ holds the two-command collaborator entry point)
│   └── scripts/                   the Stage-1 evaluation sbatch
├── stage2/rebuttal/               backbone x format x seed replicates, uninformative-belief control, tie-break teacher, word re-decoding
│   ├── README.md
│   ├── *.py                       config generation, submission, dataset construction, paired analyses
│   ├── plan_*.yaml, jobs.json     the job plans and the record of every submission
│   ├── scripts/                   generic + generated sbatch files
│   └── results/                   the analysis tables (markdown + json) quoted in the revised paper
└── stage3/                        leave-one-task-out cross-task generalisation (Track N / Track C) and Stage 3b (EIG-criterion ranking)
    ├── README.md
    ├── evaluation/                s3 / c protocols (additive patches of the Stage-2 evaluators), preflights, oracle metrics, reports
    ├── training/                  two-source balanced LoRA training (BalancedTrainer, PairedDataset)
    ├── canonical/, prompts_c/     the canonical <state>/<action> envelope and the rewritten prompt files
    ├── data/                      make_subsets.py + the manifests (sha256, row ids) of the frozen 1,800-row subsets
    ├── eig_criterion_transfer/    Stage 3b: ranking datasets, 8-way KL/CE ranker training, evaluation, final report
    ├── scripts/                   sbatch files
    └── docs/                      regression, preflight and result reports
```

### Anatomy of a bundle (`stage2/circuit/hpc_bundle/` — the movie and word bundles mirror it)

| path | role |
|---|---|
| `circuit_hypotheses.py`, `circuit_generator.py`, `circuit_evaluator.py`, `circuit_validation.py` | the task model, the Stage-1 teachers (ELBO+EIG, ELBO+Random, Exact-Bayes+EIG), the synthetic episode generator and the Stage-1 evaluator |
| `generate_episode_bank.py`, `validate_episode.py`, `split_episode_bank.py`, `report_episode_bank.py` | calibrated synthetic episode bank (disjoint from the official rows), validation, split, comparison report |
| `master_trace_schema.py`, `generate_master_traces.py`, `validate_master_traces.py`, `report_master_traces.py`, `bank_adapter.py` | teacher roll-outs on the bank ("master traces": every query, answer, belief and final decision), QC, report |
| `prompts/`, `prompts_v2/`, `sft_format.py`, `sft_format_v2.py` | the frozen chat templates (sha256-pinned by every job) and the serialisation / parsers of actions (v1) and belief scratchpads (v2) |
| `compile_sft_dataset*.py`, `validate_sft_dataset*.py`, `report_sft_dataset.py`, `belief_replay.py` | compile master traces into SFT dialogues (action-only v1, belief-scratchpad v2), leakage / causality / fidelity QC, token report |
| `freeze_pre_job_d.py`, `freeze_v2.py`, `pre_job_d_report.py`, `run_pre_job_d_pipeline.sh` | sha256 freeze of every training input + readiness report; the CPU pipeline driver (phases A-J) |
| `training/` | LoRA SFT: `train_sft.py` (torchrun DDP, HF Trainer), `assistant_masking.py`, `dataset.py`, `validate_training_setup.py` (preflight), `post_train_checks.py`, `configs/*.yaml` (one frozen config per teacher / backbone / seed), `environment.txt` (pinned GPU env) |
| `evaluation/` | the frozen official evaluator: `evaluate_official_circuit.py`, `interactive_environment.py`, `metrics.py`, `model_loader.py`, `compare_*conditions.py` (paired statistics), `report_*.py`, `preflight_official300.py`, `configs/`; `official_v2/` = the belief-scratchpad protocol and `compare_runs.py` for cross-run pairing |
| `eval_4cond/` | the four-condition evaluation (Base / ELBO+Random / ELBO+EIG / Exact-Bayes+EIG) under one evaluator, with its own preflight, tests and summary writer |
| `teacher_70b/` | the strong language-model teacher: vLLM roll-outs of Llama-3.1-70B-Instruct constrained to legal actions (`legal_logits_processor.py`, `structured_decoding.py`), SFT compile / freeze / validation, preflight, reports |
| `teacher_tiebreak.py`, `backbones.py` | the deterministic (lowest-index) tie-break Exact-Bayes teacher; backbone registry for Qwen3-8B / Llama-3.2-3B |
| `data/circuit_decoding/` | `official_test_manifest.json` (the frozen 300 official rows) and `frozen/` (sha256 lists + manifests of every frozen dataset version). The generated banks, traces and SFT files are **not** shipped — see "What is not in this repository" |
| `tests/` | CPU test-suite (pytest): generator, evaluator, leakage, trace pairing, SFT causality / fidelity, v2 belief format, training setup |
| `docs/` | Stage-1 summary, pre-Job-D report, 70B-teacher reports, the Stage-2 plan |

## Pipeline, job by job

Every job was run on a Slurm cluster (A100 nodes) from an sbatch file; `scripts/` lists them all. The order per task is:

1. **Stage 1 — teacher validation (CPU).** The Bayesian teachers and their exact / particle references are run on the
   official episodes (`circuit_evaluator.py`; movie `mtp_validation.py --tau-aware`; word `stage1_word_guess/run_eval.py`).
   Reports: `*/docs/stage1_*_summary.md` / `stage1_word_guess_report.md`.
2. **Pre-Job-D data pipeline (CPU, one sbatch).** `run_pre_job_d_pipeline.sh` (movie: same name; word: `stage2_word_guess/run_pre_job_d.py`):
   bank → master traces → QC → SFT compile → QC → freeze → readiness report. v2 (belief-scratchpad) targets are compiled from
   the *same* frozen traces by `compile_sft_dataset_v2.py` / `freeze_v2.py` (`stage2_<task>_v2_sft_compile.sbatch`, circuit `stage2_circuit_v2_data.sbatch`).
3. **Job D — student training (2 × A100).** `torchrun --standalone --nproc_per_node=2 training/train_sft.py --config training/configs/<teacher>_<backbone>_lora_seed<k>.yaml`.
   Recipe (identical across tasks, teachers and backbones): LoRA r = 32, α = 64, dropout 0.05 on q/k/v/o/gate/up/down; AdamW
   (fused) lr 2e-4, cosine, 3 % warm-up, weight decay 0.01; 3 epochs, 16 dialogues per update, bf16; checkpoint with the lowest
   validation loss on the synthetic validation split; assistant-only loss. The preflight `training/validate_training_setup.py`
   must print `READY` before submission; `post_train_checks.py` reloads base + adapter and runs a format smoke test.
4. **Job E — official evaluation (1 GPU per condition).** `evaluation/.../evaluate_official_<task>.py --config <yaml>` plays
   every official episode with each condition (base, students, controls) under the official instruction, then
   `compare_multi_conditions.py` / `compare_runs.py` produce the paired tables and `report_multi_evaluation.py` the report.
   Synthetic-row "gate" evaluations (`*_gate_synthetic200.sbatch`) were run before touching the official rows.
5. **70B teacher (T70 / S70 / E70).** `teacher_70b/submit_pipeline.sh`: vLLM roll-outs → SFT compile + freeze → Job D on the
   70B traces → official evaluation of the 8B ← 70B student.
6. **Stage 3 — cross-task generalisation.** `stage3/`: frozen 1,800-row subsets, two-source balanced training
   (`train_stage3.py`), the additive `s3` (Track N) and `c` (Track C canonical envelope) evaluation protocols patched into the
   three evaluators, held-out and source-check evaluations; `eig_criterion_transfer/` = Stage 3b (ranking 8 legal actions by
   reference EIG on two tasks, zero-shot evaluation on the third).
7. **Rebuttal / revision experiments.** `stage2/rebuttal/`: backbone × format × seed grid (Llama-3.1-8B seed 1, Qwen3-8B,
   Llama-3.2-3B; `make_configs.py` asserts that only the allowed keys differ from the frozen seed-0 configs), the
   token-matched uninformative-belief control (`make_control_dataset_circuit.py`, `analyze_control_circuit.py`), the
   deterministic tie-break teacher (`freeze_tiebreak.py`, `tiebreak_teacher_report.py`, `analyze_tiebreak_circuit.py`) and the
   Word Guess constrained re-decoding diagnostic (`analyze_word_redecode.py`).

Design rules that run through all of it: every job verifies the sha256 of every file it reads against the frozen lists;
an output directory that completed is never overwritten; the official benchmark rows are never used for training, model
selection or smoke tests; base and students see byte-identical prompts (no scratchpad instruction is added at evaluation).

## Environments

Two conda environments were used (the word bundle ships `env/setup_env.sh` + `env/requirements_stage2_word.txt` that
reproduce the GPU one; the circuit and movie bundles ship `requirements.txt` for the CPU one and `training/environment.txt`
as the full pinned freeze of the GPU one):

| name in the scripts | purpose | contents |
|---|---|---|
| `mtp_circuit` | CPU pipeline: teachers, episode banks, traces, SFT compile, tests | python 3.10, numpy ≥ 2, torch ≥ 2.2 (CPU), pytest; optional `datasets` (only to re-download official rows), `transformers` (token counts) |
| `mtp_circuit_train` | GPU: training, evaluation, 70B teacher | python 3.10, torch 2.8 (CUDA 12.8), transformers 4.57.1, peft 0.17.1, accelerate 1.10.1, safetensors 0.6.2, vllm 0.11 (70B teacher only) |

Models: `meta-llama/Llama-3.1-8B-Instruct` (gated; ~16 GB), `meta-llama/Llama-3.1-70B-Instruct` (70B teacher only),
`Qwen/Qwen3-8B` and `meta-llama/Llama-3.2-3B-Instruct` (rebuttal backbones). All jobs run offline
(`HF_HUB_OFFLINE=1`, `local_files_only: true`), so the checkpoints must be in the Hugging Face cache or at the local path set
in the config / `cluster_config.sh` beforehand (`stage2/word/hpc_bundle_word/collab/download_model.sh` shows the download).

## Getting started

```bash
git clone <this repository> ~/paper_distilliation      # the sbatch files and docs assume this location (~/paper_distilliation)
cd ~/paper_distilliation
bash set_repo_root.sh                                  # rewrites /path/to/REPO_ROOT -> $PWD in every script / config / doc
#   optional: bash set_repo_root.sh --conda /path/to/your/conda --account your_slurm_account

conda create -n mtp_circuit python=3.10 numpy "torch>=2.2" pytest -c pytorch -c conda-forge   # CPU env (or pip install -r stage2/circuit/hpc_bundle/requirements.txt)
bash stage2/word/hpc_bundle_word/env/setup_env.sh mtp_circuit_train                         # GPU env (torch cu128 + pinned transformers/peft)

# CPU tests (login node is fine)
cd stage2/circuit/hpc_bundle   && python -m pytest tests -q -p no:cacheprovider
cd ../../movie/hpc_bundle_movie && MTP_OFFLINE=1 python -m pytest tests -q -p no:cacheprovider
cd ../../word/hpc_bundle_word   && python -m pytest tests -q -p no:cacheprovider \
                                 && python -m pytest training/tests -q -p no:cacheprovider \
                                 && python -m pytest evaluation/official/tests -q -p no:cacheprovider
cd ../../../stage3              && python -m pytest evaluation/tests training/tests eig_criterion_transfer/tests -q
```

The suites are CPU-only and need no model weights. A few tests inspect artefacts that only exist after a job has run (the
generated SFT files, the preflight reports, the symlinks in `scripts/` resolved to your clone), e.g. the movie
`training/tests/test_training_setup.py`; they are meant to be run from the bundle after the pre-Job-D pipeline, and skip or
fail before that.

Then, per task, follow the job order above with the sbatch files in `scripts/` (edit `#SBATCH --account`, `--partition` and
the `ENV=` line for your cluster), or run the same commands by hand on an allocated node — every sbatch file is short and
shows the exact command line. The word bundle's `collab/README.md` is the most compact walk-through (two sbatch commands
take a fresh machine from the environment to the official-400 results).

### Placeholders

Personal and cluster-specific strings were replaced before publication:

| placeholder | meaning |
|---|---|
| `/path/to/REPO_ROOT` | absolute path of this repository (`set_repo_root.sh` fills it in) |
| `/path/to/conda` | the conda installation holding `envs/mtp_circuit` and `envs/mtp_circuit_train` |
| `/path/to/home` | the home directory (Hugging Face cache `~/.cache/huggingface/hub/...` in some configs) |
| `/path/to/OFFLOAD_DIR` | where finished training checkpoints were moved to free quota (rebuttal only) |
| `YOUR_SLURM_ACCOUNT` | the `#SBATCH --account=` value |

## Data

* `*/data/*/official_test_manifest.json` — the frozen official MTP test rows for each task (circuit 300, movie 1,000, word
  400) with their hashes, built once by `official_test_manifest*.py` / `stage1_word_guess/make_manifest.py` from the public
  MTP benchmark release; every evaluator checks the manifest's sha256 before it runs.
* `stage2/word/hpc_bundle_word/data/word_pool/` — the Wordle word lists (sources in `SOURCES.md`) the Word Guess
  vocabularies are drawn from; `data/hf_snapshot/` — the official instruction and test split snapshot.
* `*/data/*/frozen/` — manifests + sha256 lists of every frozen dataset version (`circuit_pre_job_d_v1`, `circuit_sft_v2`,
  `movie_v2_sft`, `word_sft_v2`, the 70B-teacher SFT sets, the control and tie-break sets). Re-running the pipeline on the same
  manifest reproduces these files; the lists let you verify that byte-for-byte.
* `stage3/data/manifests/` — row ids and hashes of the 1,800-row Stage-3 subsets (`make_subsets.py` rebuilds them).

## What is not in this repository

Kept out on purpose to keep the repository small (14 MB instead of 28 GB) and code-focused:

| left out | size | where it came from / how to regenerate |
|---|---|---|
| trained LoRA adapters and every evaluation run (`*/outputs/`) | ~20 GB | Jobs D and E; per-episode JSON, `results_table.md` and `evaluation_report.md` are summarised in `*/docs/` and `stage2/rebuttal/results/` |
| generated data: episode banks, master traces, SFT jsonl, 70B traces, Stage-3 subsets and ranking banks (`*/data/**` except manifests) | ~2.5 GB | the pre-Job-D pipelines regenerate them deterministically; hashes in `frozen/` |
| Slurm logs (`*/logs/`), Stage-1 raw result files (`*/results/`), hand-off tarballs, `.bak*` / `*superseded*` copies, figures | | |
| paper sources and PDFs, reviews, planning documents (`stepbystep/`), the pre-bundle legacy code, the pre-paper movie experiment | | the paper is the reference; the bundle READMEs still mention these paths |

Because of this, a few references inside the bundle READMEs and docs (to `summary.md`, `stepbystep/`, `legacy_pre_bundle/`,
`outputs/...`, Slurm job ids) point to material that is not shipped; they are kept as the record of what was run.

## License

The code is released under the MIT License (see `LICENSE`). The official MTP test rows in `*/data/*/official_test_manifest.json`
and the word lists in `data/word_pool/` are redistributed from their original sources under their own terms (see
`data/word_pool/SOURCES.md`); the Llama, Qwen and MTP assets the pipeline downloads are governed by their respective licenses.

## Citation

```bibtex
@article{learning-what-to-ask,
  title   = {Learning What to Ask and What to Believe: Distilling a Variational Bayesian Agent into Language Models},
  author  = {<authors>},
  year    = {2026},
  note    = {<venue / arXiv identifier>}
}
```
