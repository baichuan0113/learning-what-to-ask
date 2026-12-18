#!/bin/bash
#SBATCH --job-name=s3b_joint_MC_to_W_shuffled
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=10:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage3/eig_criterion_transfer/logs/%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage3/eig_criterion_transfer/logs/%x_%j.err
# Stage 3b option 1: joint policy + ranking training, MC_to_W / shuffled (configs/train/MC_to_W_joint_shuffled.yaml), 2 x A100.
set -euo pipefail
source /path/to/REPO_ROOT/stage3/scripts/stage3_env.sh
cd /path/to/REPO_ROOT/stage3/eig_criterion_transfer
echo "job ${SLURM_JOB_ID:-nojob} on $(hostname) start $(date -u +%FT%TZ)"
nvidia-smi -L || true
[ -f outputs/train/MC_to_W_joint_shuffled/TRAINING_COMPLETE ] && { echo "already complete"; exit 0; }
"$PY" -m torch.distributed.run --standalone --nproc_per_node=2 training/train_joint.py --config configs/train/MC_to_W_joint_shuffled.yaml
echo "STAGE3B JOINT TRAIN COMPLETE MC_to_W shuffled $(date -u +%FT%TZ)"
