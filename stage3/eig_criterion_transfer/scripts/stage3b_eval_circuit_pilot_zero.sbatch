#!/bin/bash
#SBATCH --job-name=s3b_eval_circuit_zero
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
# Stage 3b pilot, zero-training conditions only (amendment 1): base + Track C S3A-c + Track N S3A + Stage-2 in-domain circuit student on the
# circuit bank rows 0-99 and the source validation banks; shortcut variants for the base.  Writes into the pilot output dir; the chained
# pilot job later skips these files and adds the trained conditions.
set -euo pipefail
source /path/to/REPO_ROOT/stage3/scripts/stage3_env.sh
cd /path/to/REPO_ROOT/stage3/eig_criterion_transfer
echo "job ${SLURM_JOB_ID:-nojob} on $(hostname) start $(date -u +%FT%TZ)"
"$PY" evaluation/evaluate_ranker.py --config configs/eval/circuit_pilot.yaml --conditions base,trackc_s3a,trackn_s3a,indomain_circuit
"$PY" evaluation/report.py --config configs/eval/circuit_pilot.yaml --out docs/pilot_report_zero_training.md --title "Stage 3b pilot: zero-training conditions on circuit rows 0-99"
echo "STAGE3B EVAL COMPLETE circuit_zero $(date -u +%FT%TZ)"
