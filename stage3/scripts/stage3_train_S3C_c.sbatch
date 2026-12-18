#!/bin/bash
#SBATCH --job-name=stage3_train_S3C_c
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=5:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage3/logs/%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage3/logs/%x_%j.err
# Stage 3 TRACK C run S3C (plan rev 2, Appendix A; gate G0 FAILED 2026-09-16 -> canonical outer interface): train the cross-task
# ELBO+EIG student on the canonical-envelope copies of the same two frozen 1,800-row subsets (config circuit_word_to_movie_c.yaml), 2 x A100.
#   sbatch /path/to/REPO_ROOT/stage3/scripts/stage3_train_S3C_c.sbatch
export RUN=S3C_c
export CONFIG=/path/to/REPO_ROOT/stage3/training/configs/circuit_word_to_movie_c.yaml
exec bash /path/to/REPO_ROOT/stage3/scripts/stage3_train_driver.sh
