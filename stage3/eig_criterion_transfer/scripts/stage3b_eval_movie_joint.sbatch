#!/bin/bash
#SBATCH --job-name=s3b_eval_movie_joint
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage3/eig_criterion_transfer/logs/%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage3/eig_criterion_transfer/logs/%x_%j.err
# Stage 3b option 1: Stage 3b option 1: CW -> Movie held-out (1,000 rows) + source checks
set -euo pipefail
source /path/to/REPO_ROOT/stage3/scripts/stage3_env.sh
cd /path/to/REPO_ROOT/stage3/eig_criterion_transfer
echo "job ${SLURM_JOB_ID:-nojob} on $(hostname) start $(date -u +%FT%TZ)"
"$PY" evaluation/evaluate_ranker.py --config configs/eval/movie_joint_rows1000.yaml
"$PY" evaluation/report.py --config configs/eval/movie_joint_rows1000.yaml --out docs/report_movie_joint.md --title "Stage 3b option 1: CW -> Movie held-out (1,000 rows) + source checks"
echo "STAGE3B EVAL COMPLETE movie_joint $(date -u +%FT%TZ)"
