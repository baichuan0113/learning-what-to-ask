#!/bin/bash
#SBATCH --job-name=stage3_c_circuit
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=12:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage3/logs/%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage3/logs/%x_%j.err
# Stage 3 TRACK C (plan rev 2, Appendix A): circuit: HELD-OUT S3A-c + source checks S3B-c / S3C-c + the base, all under protocol c (4 conditions, one GPU each; resumes the prelim rows).
# Config: stage3/evaluation/configs/c_circuit_official300.yaml.  Per-episode resumable (re-submit after a timeout).  Chained with --dependency=afterok on the
# Track C training jobs.  sbatch /path/to/REPO_ROOT/stage3/scripts/stage3_c_circuit.sbatch
export TASK=circuit
export CONFIG=/path/to/REPO_ROOT/stage3/evaluation/configs/c_circuit_official300.yaml
export WALL_LIMIT_S=43200
exec bash /path/to/REPO_ROOT/stage3/scripts/stage3_eval_driver.sh
