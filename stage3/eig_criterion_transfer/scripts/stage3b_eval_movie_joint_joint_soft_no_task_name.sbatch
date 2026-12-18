#!/bin/bash
#SBATCH --job-name=s3b_eval_movie_joint_soft_no_task_name
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=8:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage3/eig_criterion_transfer/logs/%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage3/eig_criterion_transfer/logs/%x_%j.err
# Stage 3b option 1: CW -> Movie held-out evaluation, condition joint_soft, shortcut variant no_task_name only (held-out bank; ~2 h; resumable).
set -euo pipefail
source /path/to/REPO_ROOT/stage3/scripts/stage3_env.sh
cd /path/to/REPO_ROOT/stage3/eig_criterion_transfer
echo "job ${SLURM_JOB_ID:-nojob} on $(hostname) start $(date -u +%FT%TZ)"
"$PY" evaluation/evaluate_ranker.py --config configs/eval/movie_joint_rows1000.yaml --conditions joint_soft --banks heldout_movie --variants no_task_name
echo "STAGE3B EVAL COMPLETE movie_joint_soft_no_task_name $(date -u +%FT%TZ)"
