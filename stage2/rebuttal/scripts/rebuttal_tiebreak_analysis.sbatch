#!/bin/bash
#SBATCH --job-name=reb_tiebreak_analysis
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
set -uo pipefail
PY=/path/to/conda/envs/mtp_circuit_train/bin/python
cd /path/to/REPO_ROOT/stage2/circuit/hpc_bundle
CFG=evaluation/official_v2/configs/tiebreak_official300_seed0.yaml
echo "job $SLURM_JOB_ID on $(hostname) start $(date)"
"$PY" evaluation/official_v2/compare_runs.py --config "$CFG" --other-dir outputs/stage2_circuit/eval_official300_4cond_seed0 \
   --pairs "exact_bayes_eig_lowidx_student:exact_bayes_eig_student,exact_bayes_eig_lowidx_student:elbo_eig_student,exact_bayes_eig_lowidx_student:base" \
   --other-display "base=Base Llama-3.1-8B-Instruct,exact_bayes_eig_student=8B <- Exact-Bayes+EIG (action-only),elbo_eig_student=8B <- ELBO+EIG (action-only)" || echo "(compare_runs failed)"
"$PY" /path/to/REPO_ROOT/stage2/rebuttal/analyze_tiebreak_circuit.py || { echo "ANALYSIS FAILED"; exit 1; }
echo "TIEBREAK ANALYSIS COMPLETE $(date)"
