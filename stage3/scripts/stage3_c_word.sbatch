#!/bin/bash
#SBATCH --job-name=stage3_c_word
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=48
#SBATCH --mem=384G
#SBATCH --time=12:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage3/logs/%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage3/logs/%x_%j.err
# Stage 3 TRACK C (plan rev 2, Appendix A): word: HELD-OUT S3B-c + source checks S3A-c / S3C-c + the base, all under protocol c (sharded over 8 GPUs).
# Config: stage3/evaluation/configs/c_word_official400.yaml.  Per-episode resumable (re-submit after a timeout).  Chained with --dependency=afterok on the
# Track C training jobs.  sbatch /path/to/REPO_ROOT/stage3/scripts/stage3_c_word.sbatch
export TASK=word
export CONFIG=/path/to/REPO_ROOT/stage3/evaluation/configs/c_word_official400.yaml
export WALL_LIMIT_S=43200
exec bash /path/to/REPO_ROOT/stage3/scripts/stage3_eval_driver.sh
