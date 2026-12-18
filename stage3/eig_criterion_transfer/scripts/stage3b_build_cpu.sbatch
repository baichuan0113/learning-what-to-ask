#!/bin/bash
#SBATCH --job-name=stage3b_build
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=6:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage3/eig_criterion_transfer/logs/%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage3/eig_criterion_transfer/logs/%x_%j.err
# Stage 3b (plan phases 3-4): build the frozen source ranking datasets (train: 4 states x 1 set per dialogue, both candidate-set
# variants; val: 2 states x 1 set) for the three tasks and the three official held-out evaluation state banks (EIG-greedy + random
# rollouts, 4 states x 2 sets).  CPU work (numpy); the GPU is requested only because every job on this cluster carries one.
set -euo pipefail
source /path/to/REPO_ROOT/stage3/scripts/stage3_env.sh
cd /path/to/REPO_ROOT/stage3/eig_criterion_transfer
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
echo "job ${SLURM_JOB_ID:-nojob} on $(hostname) start $(date -u +%FT%TZ)"
# source datasets: word and circuit first (fast), movie last; the circuit evaluation bank early so the prelim can start as soon as training ends
for t in word circuit movie; do
  for split in train val; do
    ns=4; [ "$split" = val ] && ns=2
    [ -f data/source/$t/${split}.manifest.json ] || "$PY" build/build_ranking_examples.py --task $t --split $split --states-per-episode $ns --sets-per-state 1 --seed 0 --out data/source/$t/$split.jsonl
    [ -f data/source/$t/${split}_teacher.manifest.json ] || "$PY" build/build_ranking_examples.py --task $t --split $split --states-per-episode $ns --sets-per-state 1 --seed 0 --include-teacher-action --out data/source/$t/${split}_teacher.jsonl
  done
  if [ "$t" = circuit ]; then [ -f data/eval/circuit_official300/bank.manifest.json ] || "$PY" build/build_eval_state_bank.py --task circuit --rows 300 --out data/eval/circuit_official300/bank.jsonl; fi
done
[ -f data/eval/word_official400/bank.manifest.json ] || "$PY" build/build_eval_state_bank.py --task word --rows 400 --out data/eval/word_official400/bank.jsonl
[ -f data/eval/movie_official1000/bank.manifest.json ] || "$PY" build/build_eval_state_bank.py --task movie --rows 1000 --out data/eval/movie_official1000/bank.jsonl
"$PY" build/qc_dataset.py --out docs/dataset_qc.md || echo "qc_dataset.py not available yet (run later on the login node)"
echo "STAGE3B BUILD COMPLETE $(date -u +%FT%TZ)"
