#!/bin/bash
#SBATCH --job-name=stage2_movie_v2_gate2_finalize
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/logs/slurm_%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/logs/slurm_%x_%j.err
# Stage-2 gate finalizer: merges the six conditions' episode files (finalize), paired comparison, report, gate verdict.  CPU only
# (gpu:1 is the cluster placeholder).  Submit afterok on the two worker jobs.
set -euo pipefail
ENV=/path/to/conda/envs/mtp_circuit_train
export PATH="$ENV/bin:$PATH"
PYTHON="$ENV/bin/python"
BUNDLE=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie
CONFIG=$BUNDLE/evaluation/official_v2/configs/gate2_synthetic200.yaml
OUT=$BUNDLE/outputs/stage2_movie/v2_gate2_synthetic200_seed0
EVALUATE="$PYTHON evaluation/official_v2/evaluate_official_movie.py --config $CONFIG"
CONDS=(elbo_random_student_v2 elbo_unc_student_v2 particle_bayes_eig_student_v2 elbo_random_student elbo_unc_student particle_bayes_eig_student)
cd "$BUNDLE"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 MTP_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8
echo "job $SLURM_JOB_ID on $(hostname) start $(date)"
for c in "${CONDS[@]}"; do
  $EVALUATE --condition "$c" --mode finalize > "$OUT/logs/finalize_$c.log" 2>&1 || { echo "finalize FAILED: $c"; tail -n 3 "$OUT/logs/finalize_$c.log"; exit 1; }
  n=$(wc -l < "$OUT/$c/trajectories.jsonl"); echo "$c: $n rows"; [ "$n" -eq 200 ] || { echo "STOP: $c has $n rows"; exit 4; }
done
"$PYTHON" evaluation/official_v2/compare_multi_conditions.py --config "$CONFIG"
"$PYTHON" evaluation/official_v2/report_multi_evaluation.py --config "$CONFIG" > "$OUT/logs/report.log"
"$PYTHON" evaluation/official_v2/gate_verdict.py --config "$CONFIG"
"$PYTHON" -m pip list --format=freeze 2>/dev/null > "$OUT/environment.txt" || true
echo "M-G2 COMPLETE $(date)"
