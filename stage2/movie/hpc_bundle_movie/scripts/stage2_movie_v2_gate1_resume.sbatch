#!/bin/bash
#SBATCH --job-name=s2_movie_g1_v2_gate_resume
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:6
#SBATCH --cpus-per-task=48
#SBATCH --mem=256G
#SBATCH --time=03:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/logs/slurm_%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/logs/slurm_%x_%j.err
# Resume of M-G1 528282 (failed at start-up on a config-copy race; base_v2 and elbo_eig_student 200/200 rows, elbo_eig_student_v2
# 100/200): the remaining rows of every condition are spread over SIX shards (--shard k/6; rows already on disk are skipped), then
# finalize x3 -> compare -> report -> gate verdict.  Same config, same evaluator (only the config copy was made atomic).
#   sbatch /path/to/REPO_ROOT/scripts/stage2_movie_v2_gate1_resume.sbatch

set -euo pipefail
ENV=/path/to/conda/envs/mtp_circuit_train
export PATH="$ENV/bin:$PATH"
PYTHON="$ENV/bin/python"
BUNDLE=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie
CONFIG=$BUNDLE/evaluation/official_v2/configs/gate1_synthetic200.yaml
OUT=$BUNDLE/outputs/stage2_movie/v2_gate1_synthetic200_seed0
ORIG=$BUNDLE/scripts/stage2_movie_v2_gate1_synthetic200.sbatch
EVALUATE="$PYTHON evaluation/official_v2/evaluate_official_movie.py --config $CONFIG"
CONDS=(base_v2 elbo_eig_student_v2 elbo_eig_student)
N_ROWS=200; NSHARD=6
cd "$BUNDLE"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 MTP_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
echo "job $SLURM_JOB_ID on $(hostname) start $(date)"
sha256sum --quiet -c data/movie_recommendation/frozen/movie_pre_job_d_v1_sha256.txt && echo "frozen v1: OK"
sha256sum --quiet -c data/movie_recommendation/frozen/movie_v2_sft_sha256.txt && echo "frozen v2 sft: OK"
"$PYTHON" evaluation/official_v2/preflight_v2.py --config "$CONFIG" --slurm-script "$ORIG" --report "$OUT/logs/preflight_resume_${SLURM_JOB_ID}.md" --allow-partial-output --skip-pytest
for c in "${CONDS[@]}"; do echo "$c: $(ls $OUT/$c/episodes 2>/dev/null | wc -l)/$N_ROWS rows on disk"; done

# remaining rows of every condition, six shards each in turn (conditions with nothing left exit at once)
for c in "${CONDS[@]}"; do
  n=$(ls "$OUT/$c/episodes" 2>/dev/null | wc -l); [ "$n" -ge "$N_ROWS" ] && { echo "$c complete, skipping"; continue; }
  PIDS=()
  for (( s=0; s<NSHARD; s++ )); do
    CUDA_VISIBLE_DEVICES=$s $EVALUATE --condition "$c" --mode full --shard "$s/$NSHARD" > "$OUT/logs/resume_${c}_shard${s}.log" 2>&1 &
    PIDS+=($!)
  done
  FAIL=0; for i in "${!PIDS[@]}"; do wait "${PIDS[$i]}" || { echo "resume FAILED: $c shard $i"; FAIL=1; }; done
  tail -n 1 "$OUT"/logs/resume_${c}_shard*.log
  [ "$FAIL" -ne 0 ] && { echo "RESUME FAILED"; exit 1; }
done
for c in "${CONDS[@]}"; do
  $EVALUATE --condition "$c" --mode finalize > "$OUT/logs/finalize_$c.log" 2>&1 || { echo "finalize FAILED: $c"; tail -n 3 "$OUT/logs/finalize_$c.log"; exit 1; }
  n=$(wc -l < "$OUT/$c/trajectories.jsonl"); echo "$c: $n rows"; [ "$n" -eq "$N_ROWS" ] || { echo "STOP: $c has $n rows"; exit 4; }
done
"$PYTHON" evaluation/official_v2/compare_multi_conditions.py --config "$CONFIG"
"$PYTHON" evaluation/official_v2/report_multi_evaluation.py --config "$CONFIG" > "$OUT/logs/report.log"
"$PYTHON" evaluation/official_v2/gate_verdict.py --config "$CONFIG"
"$PYTHON" -m pip list --format=freeze 2>/dev/null > "$OUT/environment.txt" || true
echo "M-G1 COMPLETE $(date)"
