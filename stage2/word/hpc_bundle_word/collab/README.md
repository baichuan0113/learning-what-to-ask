# Stage-2 Word Guess distillation — how to run the two jobs (collaborator hand-off)

Everything is inside this one folder (`hpc_bundle_word/`): code, the frozen official MTP Word Guess rows (400), the word lists,
the Stage-1 teacher code and results, the two Slurm job scripts, the environment spec.  Nothing else is needed except the
base model `meta-llama/Llama-3.1-8B-Instruct` (gated on Hugging Face; ~16 GB) and a GPU node.

## 1. One-time setup (login node)

```bash
cd hpc_bundle_word
bash env/setup_env.sh mtp_word                 # conda env: python 3.10, torch 2.8.0 (cu128), transformers 4.57.1, peft 0.17.1 ...
huggingface-cli login                          # a token with access to meta-llama/Llama-3.1-8B-Instruct
bash collab/download_model.sh                  # -> models/Llama-3.1-8B-Instruct (skip if the checkpoint already exists somewhere)
```
Edit `collab/cluster_config.sh` (two lines):
```bash
export WORD_PYTHON=/path/to/conda/envs/mtp_word/bin/python
export MTP_BASE_MODEL=/absolute/path/to/hpc_bundle_word/models/Llama-3.1-8B-Instruct   # or the HF id if it is already in $HF_HOME
```
Check: `$WORD_PYTHON collab/check_env.py` must end with `ENV OK`.

## 2. Job 1 — ELBO+EIG v2 student on the first 100 official rows (2 GPUs, ~2.5-3.5 h)

```bash
cd hpc_bundle_word
sbatch collab/job1_elbo_eig_first100.sbatch            # add --partition=<p> --account=<a> if your cluster needs them
```
What it does: environment check → CPU tests → data pipeline W-A (synthetic vocabularies, Stage-1 regression, teacher traces,
SFT datasets, freeze) → W-C2 (the v2 letter-level scratchpad SFT datasets compiled from the same traces, QC, freeze) → trains the
ELBO+EIG v2 student (LoRA, 2 x A100, ~1 h) → evaluates it on official rows 0-99 (~1-1.5 h) → packs
`results_to_send/job1_<timestamp>.tar.gz`.  **Send that file back.**  Watch `logs/word_job1_elbo_eig_first100_<jobid>.out`;
it ends with `JOB1 COMPLETE`.

Student format ("v2", 2026-09-14): every assistant turn after the first writes `<feedback>` (the previous guess's letters paired
with the colours), `<check>` (every previously listed candidate with its elimination reason or `ok`), the surviving
`<candidates>` spelled letter by letter, then `<attempt>WORD</attempt>`; only the last `<attempt>` is scored.  The earlier "v1"
student (a packed `<candidates>` line only) could not track the feedback (mean 31.9 attempts on rows 0-99); its configs are kept
under `evaluation/official/configs/v1/` for reference and are not run by these jobs.

## 3. Job 2 — all students on all 400 official rows (up to 8 GPUs, ~8-11 h on 8 x A100)

```bash
cd hpc_bundle_word
sbatch collab/job2_all_students_official400.sbatch     # same --partition/--account flags; --gres=gpu:4 also works (slower)
```
What it does: trains the three remaining students (ELBO+Random v2, Exact Bayes+EIG v2, ELBO+EIG action-only ablation; 2 GPUs
each, in parallel) → evaluates base + 4 students on the 400 official rows and the 4 students on 400 synthetic test rows →
statistics, report → packs `results_to_send/job2_<timestamp>.tar.gz` (includes the LoRA adapters, ~700 MB).  **Send that file
back.**  The log ends with `JOB2 COMPLETE`.

## 4. If something goes wrong

- **Time limit hit / node failure**: just `sbatch` the same script again.  Every phase is resumable: finished phases are
  skipped, evaluations resume per episode, trained adapters are reused.
- **`ENV NOT OK`**: the python path or the model path in `collab/cluster_config.sh` is wrong (the model directory must contain
  `config.json`, `tokenizer.json` and the `model-0000x-of-00004.safetensors` shards).
- **Different GPU count**: job 1 needs exactly 2 GPUs (the training recipe is 2 x 8 dialogues per step); job 2 works with 2-8
  GPUs (`--gres=gpu:N`), fewer GPUs simply take longer.  Only A100/H100-class GPUs (80 GB, bf16) were tested.
- **Out of memory in training**: unlikely (peak ~30 GB per GPU); if it happens set `per_device_train_batch_size: 1` and
  `gradient_accumulation_steps: 8` in ALL four files under `training/configs/` (same global batch).
- **No internet on compute nodes**: fine, the jobs run fully offline once the model is on disk.
- Anything else: send back the `logs/` folder.

## 5. What is in the result tarballs

`SUMMARY.md` (headline table), `evaluation/<run>/` (per-episode trajectories, metrics, paired statistics, `evaluation_report.md`),
`training/<student>/` (training report, loss curves, smoke test, adapter hashes; job 2 also the adapters), `bundle_state/`
(data-pipeline reports, preflights, logs, frozen hash lists).  No official row is ever used for training.

## Preliminary result on the first 100 rows (added 2026-09-15)

`collab/prelim_official100_5cond.sbatch` evaluates base + the four trained students on official rows 0-99 under one frozen evaluator
(`evaluation/official/configs/prelim_official100_5cond.yaml`, the 400-row config with `rows.limit` 100 and its own output dir). Evaluation only:
run it after job 2's training phase. It is sized for a short queue (2 GPUs, 4 h) and is idempotent, so submit it as a chain of identical jobs
(`--dependency=afterany:<previous>`; see the header): completed conditions are finalized and skipped, unfinished ones resume per episode, and the
job that finishes the last row runs compare / report / collect (`results_to_send/prelim_<timestamp>.tar.gz`; ends with `PRELIM COMPLETE`).

Ran on the SMU SuperPOD on 2026-09-15 as Slurm 530939 -> 530940 -> 530941 (14:59 -> 19:30 CDT; the first job hit its 4 h limit during the base shards, the second finished everything in 30 min, the third only collected). Results: `outputs/stage2_word/eval_prelim_official100_5cond_seed0/{results_table.md,evaluation_report.md}` and `results_to_send/prelim_20260916T003031Z.tar.gz`. Headline (mean attempts / Success@3, rows 0-99): base 32.85 / 0.07; ELBO+EIG v2 3.09 / 0.96 (identical to job 1); ELBO+Random v2 3.07 / 0.78; Exact-Bayes+EIG v2 3.28 / 0.94; ELBO+EIG action-only 19.03 / 0.11. Discussion in `summary.md` (Word Guess, Stage 2 v2).
