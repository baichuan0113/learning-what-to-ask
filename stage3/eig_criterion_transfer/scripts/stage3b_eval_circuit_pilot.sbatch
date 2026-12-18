#!/bin/bash
#SBATCH --job-name=s3b_eval_circuit_pilot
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
# Stage 3b PILOT (plan phase 6): all conditions on the circuit held-out bank rows 0-99 + the source validation banks; shortcut variants.
set -euo pipefail
source /path/to/REPO_ROOT/stage3/scripts/stage3_env.sh
cd /path/to/REPO_ROOT/stage3/eig_criterion_transfer
echo "job ${SLURM_JOB_ID:-nojob} on $(hostname) start $(date -u +%FT%TZ)"
"$PY" evaluation/evaluate_ranker.py --config configs/eval/circuit_pilot.yaml
"$PY" evaluation/report.py --config configs/eval/circuit_pilot.yaml --out docs/pilot_report.md || echo "report.py pending"
echo "STAGE3B EVAL COMPLETE circuit_pilot $(date -u +%FT%TZ)"
