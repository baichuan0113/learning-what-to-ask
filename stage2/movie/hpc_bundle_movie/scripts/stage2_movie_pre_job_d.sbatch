#!/bin/bash
#SBATCH --job-name=s2_movie_prejobd
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/logs/slurm_%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/logs/slurm_%x_%j.err
# Job M-A (plan section 20): CPU-only pre-Job-D pipeline for Movie Recommendation.  --gres=gpu:1 is present only because
# this cluster rejects jobs without a GPU request; CUDA_VISIBLE_DEVICES is emptied below so torch never touches the GPU.
# Submit (agent, authorised for this task):
#   sbatch /path/to/REPO_ROOT/scripts/stage2_movie_pre_job_d.sbatch
# Restart from a later phase:
#   sbatch --export=ALL,PHASE_FROM=E /path/to/REPO_ROOT/scripts/stage2_movie_pre_job_d.sbatch

set -euo pipefail
export PYTHON=/path/to/conda/envs/mtp_circuit/bin/python
export WORKERS=${SLURM_CPUS_PER_TASK:-32}
export MTP_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=""
echo "job $SLURM_JOB_ID on $(hostname), cpus=$WORKERS, start $(date)"
cd /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie
bash run_pre_job_d_pipeline.sh "${PHASE_FROM:-A}"
echo "end $(date)"
