#!/bin/bash
#SBATCH --job-name=stage3_train_S3B
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=6:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage3/logs/%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage3/logs/%x_%j.err
# Stage 3 run S3B (plan rev 2, section 8): train the cross-task ELBO+EIG student movie_circuit_to_word on 2 x A100 (config
# stage3/training/configs/movie_circuit_to_word.yaml).  Launch only after the P0 gate G0 has been decided (Track N).  The human submits:
#   sbatch /path/to/REPO_ROOT/stage3/scripts/stage3_train_S3B.sbatch
export RUN=S3B
export CONFIG=/path/to/REPO_ROOT/stage3/training/configs/movie_circuit_to_word.yaml
exec bash /path/to/REPO_ROOT/stage3/scripts/stage3_train_driver.sh
