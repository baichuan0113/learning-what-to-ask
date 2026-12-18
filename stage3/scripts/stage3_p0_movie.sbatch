#!/bin/bash
#SBATCH --job-name=stage3_p0_movie
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=384G
#SBATCH --time=12:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage3/logs/%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage3/logs/%x_%j.err
# Stage 3 pilot P0 (plan rev 2, section 4): movie -- the Stage-2 ELBO+EIG students of the other two tasks zero-shot on the
# official movie rows + the base, all under the s3 protocol.  Config: stage3/evaluation/configs/p0_movie_official400.yaml.
# Resumable (re-submit after a timeout).  The human submits:
#   sbatch /path/to/REPO_ROOT/stage3/scripts/stage3_p0_movie.sbatch
export TASK=movie
export CONFIG=/path/to/REPO_ROOT/stage3/evaluation/configs/p0_movie_official400.yaml
export WALL_LIMIT_S=43200
exec bash /path/to/REPO_ROOT/stage3/scripts/stage3_eval_driver.sh
