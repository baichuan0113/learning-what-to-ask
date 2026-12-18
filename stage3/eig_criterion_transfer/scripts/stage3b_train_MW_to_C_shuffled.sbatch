#!/bin/bash
#SBATCH --job-name=s3b_train_MW_to_C_shuffled
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=8:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage3/eig_criterion_transfer/logs/%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage3/eig_criterion_transfer/logs/%x_%j.err
# Stage 3b ranker training: MW_to_C / shuffled (config configs/train/MW_to_C_shuffled.yaml), 2 x A100, in-job preflight first.
set -euo pipefail
source /path/to/REPO_ROOT/stage3/scripts/stage3_env.sh
cd /path/to/REPO_ROOT/stage3/eig_criterion_transfer
echo "job ${SLURM_JOB_ID:-nojob} on $(hostname) start $(date -u +%FT%TZ)"
nvidia-smi -L || true
[ -f outputs/train/MW_to_C_shuffled/TRAINING_COMPLETE ] && { echo "already complete"; exit 0; }
"$PY" training/preflight_train.py --config configs/train/MW_to_C_shuffled.yaml --report logs/preflight_MW_to_C_shuffled_${SLURM_JOB_ID:-nojob}.md > logs/preflight_MW_to_C_shuffled_${SLURM_JOB_ID:-nojob}.log 2>&1 || { tail -n 5 logs/preflight_MW_to_C_shuffled_${SLURM_JOB_ID:-nojob}.log; echo "STOP: preflight NOT READY"; exit 3; }
tail -n 3 logs/preflight_MW_to_C_shuffled_${SLURM_JOB_ID:-nojob}.log
"$PY" -m torch.distributed.run --standalone --nproc_per_node=2 training/train_ranker.py --config configs/train/MW_to_C_shuffled.yaml
echo "STAGE3B TRAIN COMPLETE MW_to_C shuffled $(date -u +%FT%TZ)"
