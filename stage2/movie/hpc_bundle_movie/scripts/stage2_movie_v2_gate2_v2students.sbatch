#!/bin/bash
#SBATCH --job-name=stage2_movie_v2_gate2_v2students
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:6
#SBATCH --cpus-per-task=48
#SBATCH --mem=256G
#SBATCH --time=6:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/logs/slurm_%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/logs/slurm_%x_%j.err
# Stage-2 gate worker (v2 plan D10): conditions [elbo_random_student_v2 elbo_unc_student_v2 particle_bayes_eig_student_v2] on the 200 synthetic_test rows, GPC=2 shard(s) per condition, one shard per GPU;
# smoke (one GPU per condition) -> projection -> full runs.  Writes into the shared gate-2 output dir; the finalizer job merges.
#   sbatch --dependency=afterok:<D2 trainings> /path/to/REPO_ROOT/scripts/stage2_movie_v2_gate2_v2students.sbatch
set -euo pipefail
ENV=/path/to/conda/envs/mtp_circuit_train
export PATH="$ENV/bin:$PATH"
PYTHON="$ENV/bin/python"
BUNDLE=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie
CONFIG=$BUNDLE/evaluation/official_v2/configs/gate2_synthetic200.yaml
OUT=$BUNDLE/outputs/stage2_movie/v2_gate2_synthetic200_seed0
EVALUATE="$PYTHON evaluation/official_v2/evaluate_official_movie.py --config $CONFIG"
CONDS=(elbo_random_student_v2 elbo_unc_student_v2 particle_bayes_eig_student_v2)
GPC=2
N_ROWS=200
WALL_LIMIT_S=21600
cd "$BUNDLE"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 MTP_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-48} / 6 )) MKL_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-48} / 6 )) OPENBLAS_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-48} / 6 ))
mkdir -p "$OUT/logs"
echo "job $SLURM_JOB_ID on $(hostname) start $(date)"
sha256sum --quiet -c data/movie_recommendation/frozen/movie_pre_job_d_v1_sha256.txt && echo "frozen v1: OK"
sha256sum --quiet -c data/movie_recommendation/frozen/movie_v2_sft_sha256.txt && echo "frozen v2 sft: OK"
"$PYTHON" - <<'PY'
import torch
assert torch.cuda.is_available() and torch.cuda.device_count() == 6, torch.cuda.device_count()
PY
if [ -f "$OUT/overall_results.json" ]; then echo "STOP: $OUT already complete"; exit 3; fi
"$PYTHON" evaluation/official_v2/preflight_v2.py --config "$CONFIG" --report "$OUT/logs/preflight_in_job_${SLURM_JOB_ID}.md" --allow-partial-output --skip-pytest
# smoke: one GPU per condition
PIDS=()
for k in "${!CONDS[@]}"; do c=${CONDS[$k]}; CUDA_VISIBLE_DEVICES=$(( k * GPC )) $EVALUATE --condition "$c" --mode smoke > "$OUT/logs/smoke_$c.log" 2>&1 & PIDS+=($!); done
FAIL=0; for k in "${!PIDS[@]}"; do wait "${PIDS[$k]}" || { echo "smoke FAILED: ${CONDS[$k]}"; FAIL=1; }; done
tail -n 2 "$OUT"/logs/smoke_*.log
[ "$FAIL" -ne 0 ] && { echo "SMOKE FAILED"; exit 2; }
echo "smoke PASS $(date)"
"$PYTHON" - "$OUT" "$WALL_LIMIT_S" "$SECONDS" "$N_ROWS" "$GPC" "${CONDS[@]}" <<'PY'
import json, os, sys, glob
out, limit, elapsed, n_rows, gpc, conds = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6:]
rates = {c: json.load(open(os.path.join(out, "smoke", c, "smoke_report.json")))["seconds_per_episode"] for c in conds}
done = {c: len(glob.glob(os.path.join(out, c, "episodes", "row_*.json"))) for c in conds}
need = max(rates[c] * (n_rows - done[c]) / gpc for c in conds); remaining = limit - elapsed - 900
for c in conds: print(f"  {c:<30} {rates[c]:6.1f} s/episode  {done[c]:4d} done -> {rates[c] * (n_rows - done[c]) / gpc / 3600:5.2f} h on {gpc} GPU(s)")
print(f"projection: slowest condition needs {need / 3600:.2f} h; {remaining / 3600:.2f} h remain")
if need > remaining: print("STOP: projected runtime exceeds the wall limit -- resubmit (resumable)"); sys.exit(6)
PY
PIDS=(); LABELS=()
for k in "${!CONDS[@]}"; do c=${CONDS[$k]}; for (( s=0; s<GPC; s++ )); do
  CUDA_VISIBLE_DEVICES=$(( k * GPC + s )) $EVALUATE --condition "$c" --mode full --shard "$s/$GPC" > "$OUT/logs/full_${c}_shard${s}.log" 2>&1 & PIDS+=($!); LABELS+=("$c shard $s"); done; done
FAIL=0; for i in "${!PIDS[@]}"; do wait "${PIDS[$i]}" || { echo "full run FAILED: ${LABELS[$i]}"; FAIL=1; }; done
tail -n 1 "$OUT"/logs/full_*_shard*.log
[ "$FAIL" -ne 0 ] && { echo "FULL RUN FAILED; re-submit to resume"; exit 1; }
for c in "${CONDS[@]}"; do n=$(ls "$OUT/$c/episodes" | wc -l); echo "$c: $n rows"; [ "$n" -eq "$N_ROWS" ] || { echo "STOP: $c has $n rows"; exit 4; }; done
echo "WORKER COMPLETE $(date)"
