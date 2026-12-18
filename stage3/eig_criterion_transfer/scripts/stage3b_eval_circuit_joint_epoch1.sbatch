#!/bin/bash
#SBATCH --job-name=s3b_eval_circuit_joint_ep1
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage3/eig_criterion_transfer/logs/%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage3/eig_criterion_transfer/logs/%x_%j.err
# Stage 3b OPTION-1 PILOT (joint policy + ranking): all conditions on the circuit held-out bank rows 0-99 + the source validation banks; shortcut variants.
set -euo pipefail
source /path/to/REPO_ROOT/stage3/scripts/stage3_env.sh
cd /path/to/REPO_ROOT/stage3/eig_criterion_transfer
echo "job ${SLURM_JOB_ID:-nojob} on $(hostname) start $(date -u +%FT%TZ)"
"$PY" evaluation/evaluate_ranker.py --config configs/eval/circuit_pilot_joint_epoch1.yaml
"$PY" evaluation/report.py --config configs/eval/circuit_pilot_joint_epoch1.yaml --out docs/pilot_report_joint_epoch1.md --title "Stage 3b option 1 EARLY pilot (joint, epoch-1 checkpoints): MW -> Circuit, rows 0-99" || echo "report.py pending"
echo "STAGE3B EVAL COMPLETE circuit_pilot $(date -u +%FT%TZ)"
