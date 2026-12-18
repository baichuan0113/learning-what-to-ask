#!/bin/bash
#SBATCH --job-name=s2_circuit_prejobd
#SBATCH --partition=short
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=/path/to/REPO_ROOT/stage2/circuit/hpc_bundle/logs/slurm_%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage2/circuit/hpc_bundle/logs/slurm_%x_%j.err
# The pipeline is CPU only.  --gres=gpu:1 is present ONLY because this cluster has no CPU partition and
# sbatch rejects any job without a GPU request ("Invalid GPU request ... Access/permission denied").
# CUDA_VISIBLE_DEVICES is emptied below so torch never touches the GPU; this is not the Job-D A100 request.
# Teacher rollouts are ~0.25 s/episode/ELBO teacher.
#
# Submit (from a login node):
#   sbatch /path/to/REPO_ROOT/scripts/stage2_circuit_pre_job_d.sbatch
# Restart from a later phase (e.g. after fixing something, traces already done):
#   sbatch --export=ALL,PHASE_FROM=E /path/to/REPO_ROOT/scripts/stage2_circuit_pre_job_d.sbatch

set -euo pipefail
export PYTHON=/path/to/conda/envs/mtp_circuit/bin/python
export WORKERS=${SLURM_CPUS_PER_TASK:-32}
export MTP_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=""      # allocated GPU deliberately unused (CPU-only pipeline)
echo "job $SLURM_JOB_ID on $(hostname), cpus=$WORKERS, start $(date)"
cd /path/to/REPO_ROOT/stage2/circuit/hpc_bundle
bash run_pre_job_d_pipeline.sh "${PHASE_FROM:-A}"
echo "end $(date)"
