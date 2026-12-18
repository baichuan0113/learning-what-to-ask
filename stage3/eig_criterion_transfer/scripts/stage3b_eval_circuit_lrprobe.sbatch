#!/bin/bash
#SBATCH --job-name=s3b_eval_circuit_lrprobe
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage3/eig_criterion_transfer/logs/%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage3/eig_criterion_transfer/logs/%x_%j.err
# Stage 3b EARLY preliminary: the epoch-1 checkpoints (step 900 of 2,700) of the four MW -> C conditions on circuit rows 0-99 + source val banks.
set -euo pipefail
source /path/to/REPO_ROOT/stage3/scripts/stage3_env.sh
cd /path/to/REPO_ROOT/stage3/eig_criterion_transfer
echo "job ${SLURM_JOB_ID:-nojob} on $(hostname) start $(date -u +%FT%TZ)"
"$PY" evaluation/evaluate_ranker.py --config configs/eval/circuit_pilot_lrprobe.yaml
"$PY" evaluation/report.py --config configs/eval/circuit_pilot_lrprobe.yaml --out docs/pilot_report_lrprobe.md --title "Stage 3b LR-probe (lr 1e-3): MW -> Circuit, rows 0-99"
echo "STAGE3B EVAL COMPLETE circuit_epoch1 $(date -u +%FT%TZ)"
