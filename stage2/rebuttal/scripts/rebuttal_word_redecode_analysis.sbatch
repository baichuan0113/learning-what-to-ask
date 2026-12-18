#!/bin/bash
#SBATCH --job-name=reb_word_redecode_analysis
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=/path/to/REPO_ROOT/stage2/rebuttal/logs/slurm_%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage2/rebuttal/logs/slurm_%x_%j.err
# Paired statistics (bootstrap / McNemar / Wilcoxon) for the Word Guess seed-1 re-decoding diagnostic.
# CPU-only, reads existing outputs, writes stage2/rebuttal/results/word_seed1_redecode_paired.{json,md}.
set -uo pipefail
PY=""
for cand in /path/to/conda/envs/mtp_circuit_train/bin/python /path/to/conda/envs/mtp_circuit/bin/python; do
  if "$cand" -c "import numpy, scipy" 2>/dev/null; then PY="$cand"; break; fi
done
[ -n "$PY" ] || { echo "no python with numpy+scipy found"; exit 1; }
echo "job $SLURM_JOB_ID on $(hostname) start $(date) python=$PY"
"$PY" /path/to/REPO_ROOT/stage2/rebuttal/analyze_word_redecode.py || { echo "ANALYSIS FAILED"; exit 1; }
echo "WORD REDECODE ANALYSIS COMPLETE $(date)"
