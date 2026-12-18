#!/bin/bash
#SBATCH --job-name=stage3_p0_circuit
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=24
#SBATCH --mem=192G
#SBATCH --time=16:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage3/logs/%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage3/logs/%x_%j.err
# Stage 3 pilot P0 (plan rev 2, section 4): circuit -- the Stage-2 ELBO+EIG students of the other two tasks zero-shot on the
# official circuit rows + the base, all under the s3 protocol.  Config: stage3/evaluation/configs/p0_circuit_official300.yaml.
# Resumable (re-submit after a timeout).  The human submits:
#   sbatch /path/to/REPO_ROOT/stage3/scripts/stage3_p0_circuit.sbatch
export TASK=circuit
export CONFIG=/path/to/REPO_ROOT/stage3/evaluation/configs/p0_circuit_official300.yaml
export WALL_LIMIT_S=57600
exec bash /path/to/REPO_ROOT/stage3/scripts/stage3_eval_driver.sh
