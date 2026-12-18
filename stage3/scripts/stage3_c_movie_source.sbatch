#!/bin/bash
#SBATCH --job-name=stage3_c_movie_source
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=48
#SBATCH --mem=384G
#SBATCH --time=10:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage3/logs/%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage3/logs/%x_%j.err
# Stage 3 TRACK C (plan rev 2, Appendix A): movie SOURCE checks: S3A-c + S3B-c + the base on official rows 0-399 under protocol c with the canonical v2 prompt (sharded over 8 GPUs).
# Config: stage3/evaluation/configs/c_movie_source_official400.yaml.  Per-episode resumable (re-submit after a timeout).  Chained with --dependency=afterok on the
# Track C training jobs.  sbatch /path/to/REPO_ROOT/stage3/scripts/stage3_c_movie_source.sbatch
export TASK=movie
export CONFIG=/path/to/REPO_ROOT/stage3/evaluation/configs/c_movie_source_official400.yaml
export WALL_LIMIT_S=36000
exec bash /path/to/REPO_ROOT/stage3/scripts/stage3_eval_driver.sh
