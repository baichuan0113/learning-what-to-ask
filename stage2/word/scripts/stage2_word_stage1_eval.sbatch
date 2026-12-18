#!/bin/bash
#SBATCH --job-name=s2_word_stage1_eval
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage2/word/hpc_bundle_word/logs/slurm_%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage2/word/hpc_bundle_word/logs/slurm_%x_%j.err
# Stage 1, Section 2.3 -- Word Guess teacher validation on the official 400 rows (plan
# stage2/word/stepbystep/word_guess_stage1_section_2_3_plan.md, sections 20-24): tests -> ELBO+EIG, ELBO+Random, Exact
# Bayes+EIG (seeds 0-4, 40 turns, beta 1, eps 1e-6, ELBO Adam 1600 steps / lr 0.5 chosen by the convergence diagnostic,
# commit 0.999) -> aggregate -> figures -> Section 2.3 tex -> run manifest.  CPU only (--gres=gpu:1 is a cluster
# placeholder; CUDA_VISIBLE_DEVICES is emptied).  Resumable (existing episode records are kept).
#   sbatch /path/to/REPO_ROOT/scripts/stage2_word_stage1_eval.sbatch

set -euo pipefail
ENV=/path/to/conda/envs/mtp_circuit_train
export PATH="$ENV/bin:$PATH"
PYTHON="$ENV/bin/python"
BUNDLE=/path/to/REPO_ROOT/stage2/word/hpc_bundle_word
PKG=stage1_word_guess
RES=$BUNDLE/results/word_guess
cd "$BUNDLE"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 MTP_OFFLINE=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
WORKERS=${SLURM_CPUS_PER_TASK:-16}
COMMON="--dataset arianhosseini/mt_puzzles --subset word_guess --split test --max-turns 40 --seeds 0 1 2 3 4 --workers $WORKERS"
ELBO="--beta 1.0 --epsilon 1e-6 --elbo-steps 1600 --elbo-lr 0.5"

echo "job $SLURM_JOB_ID on $(hostname) start $(date)  python=$PYTHON  workers=$WORKERS"
mkdir -p "$RES"
# 0. frozen rows + tests (all correctness tests of plan section 20 must pass before the 400-row runs)
"$PYTHON" $PKG/data.py --audit
"$PYTHON" -m pytest $PKG/tests -q -p no:cacheprovider 2>&1 | tail -3
test "${PIPESTATUS[0]}" -eq 0 || { echo "STOP: tests failed"; exit 2; }

# 1. the three methods on all 400 rows (episode x seed records; resumable)
"$PYTHON" $PKG/run_eval.py $COMMON $ELBO --method elbo_eig    --out "$RES/elbo_eig"
"$PYTHON" $PKG/run_eval.py $COMMON $ELBO --method elbo_random --out "$RES/elbo_random"
"$PYTHON" $PKG/run_eval.py $COMMON       --method exact_eig   --out "$RES/exact_eig"

# 2. aggregate, figures, Section 2.3 tex, manifest
"$PYTHON" $PKG/aggregate.py --root "$RES" --out "$RES/summary"
"$PYTHON" $PKG/make_plots.py --summary "$RES/summary" --out "$RES/figures"
"$PYTHON" $PKG/make_section_tex.py --summary "$RES/summary" --out "$RES/section_2_3_word_guess.tex" --epsilon 1e-6 --commit-threshold 0.999
"$PYTHON" $PKG/make_manifest.py --root "$RES" --out "$RES/run_manifest.json" --slurm-script "$0"
echo "WORD GUESS STAGE 1 COMPLETE $(date)"
