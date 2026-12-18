#!/bin/bash
#SBATCH --job-name=reb_compare_backbones
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/path/to/REPO_ROOT/stage2/rebuttal/logs/slurm_%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage2/rebuttal/logs/slurm_%x_%j.err
# Cross-backbone / seed comparison table (CPU only: per-episode JSON -> paired bootstrap CIs).  Run as a job because the
# login node must not compute.  Writes stage2/rebuttal/results/compare_{circuit,movie,word}.{md,json}.
set -uo pipefail
PYTHON=/path/to/conda/envs/mtp_circuit_train/bin/python
cd /path/to/REPO_ROOT
echo "job $SLURM_JOB_ID on $(hostname) start $(date)"
"$PYTHON" stage2/rebuttal/compare_backbones.py --bundle circuit movie word --out stage2/rebuttal/results || { echo "COMPARE FAILED"; exit 1; }
echo "REBUTTAL COMPARE COMPLETE $(date)"
