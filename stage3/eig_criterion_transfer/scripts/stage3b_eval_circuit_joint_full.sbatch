#!/bin/bash
#SBATCH --job-name=s3b_eval_circuit_joint_full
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
# Stage 3b option 1: Stage 3b option 1: MW -> Circuit held-out (300 rows) + source checks
set -euo pipefail
source /path/to/REPO_ROOT/stage3/scripts/stage3_env.sh
cd /path/to/REPO_ROOT/stage3/eig_criterion_transfer
echo "job ${SLURM_JOB_ID:-nojob} on $(hostname) start $(date -u +%FT%TZ)"
"$PY" evaluation/evaluate_ranker.py --config configs/eval/circuit_joint_rows300.yaml
"$PY" evaluation/report.py --config configs/eval/circuit_joint_rows300.yaml --out docs/report_circuit_joint_full.md --title "Stage 3b option 1: MW -> Circuit held-out (300 rows) + source checks"
echo "STAGE3B EVAL COMPLETE circuit_joint_full $(date -u +%FT%TZ)"
