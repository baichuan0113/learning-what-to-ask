#!/bin/bash
#SBATCH --job-name=s2_movie_e2_v2_official1000
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=384G
#SBATCH --time=08:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/logs/slurm_%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/logs/slurm_%x_%j.err
# Job M-E2 worker (v2 plan D8): ONE condition of the official-1000 v2 evaluation, 8 shards on 8 GPUs (--shard k/8; resumable).
# Select the condition with --export=ALL,COND_INDEX=<0..4>; conditions: base_v2 elbo_eig_student_v2 elbo_random_student_v2
# elbo_unc_student_v2 particle_bayes_eig_student_v2.  Smoke (4 rows) on GPU 0 -> projection -> full.  The finalizer merges.
#   sbatch --export=ALL,COND_INDEX=1 [--dependency=afterok:<gate2 finalizer>] /path/to/REPO_ROOT/scripts/stage2_movie_v2_official1000_worker.sbatch
set -euo pipefail
ENV=/path/to/conda/envs/mtp_circuit_train
export PATH="$ENV/bin:$PATH"
PYTHON="$ENV/bin/python"
BUNDLE=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie
CONFIG=$BUNDLE/evaluation/official_v2/configs/official1000_v2.yaml
OUT=$BUNDLE/outputs/stage2_movie/eval_official1000_v2_seed0
EVALUATE="$PYTHON evaluation/official_v2/evaluate_official_movie.py --config $CONFIG"
CONDS=(base_v2 elbo_eig_student_v2 elbo_random_student_v2 elbo_unc_student_v2 particle_bayes_eig_student_v2)
: "${COND_INDEX:?set --export=ALL,COND_INDEX=<0..4>}"
c=${CONDS[$COND_INDEX]}
GPC=8
N_ROWS=1000
WALL_LIMIT_S=28800
cd "$BUNDLE"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 MTP_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
mkdir -p "$OUT/logs"
echo "job $SLURM_JOB_ID on $(hostname) start $(date) condition $c"
sha256sum --quiet -c data/movie_recommendation/frozen/movie_pre_job_d_v1_sha256.txt && echo "frozen v1: OK"
sha256sum --quiet -c data/movie_recommendation/frozen/movie_v2_sft_sha256.txt && echo "frozen v2 sft: OK"
"$PYTHON" - <<'PY'
import torch
assert torch.cuda.is_available() and torch.cuda.device_count() == 8, torch.cuda.device_count()
PY
if [ -f "$OUT/overall_results.json" ]; then echo "STOP: $OUT already complete"; exit 3; fi
"$PYTHON" evaluation/official_v2/preflight_v2.py --config "$CONFIG" --report "$OUT/logs/preflight_in_job_${SLURM_JOB_ID}.md" --allow-partial-output --skip-pytest
CUDA_VISIBLE_DEVICES=0 $EVALUATE --condition "$c" --mode smoke > "$OUT/logs/smoke_$c.log" 2>&1 || { echo "smoke FAILED: $c"; tail -n 3 "$OUT/logs/smoke_$c.log"; exit 2; }
tail -n 2 "$OUT/logs/smoke_$c.log"
"$PYTHON" - "$OUT" "$WALL_LIMIT_S" "$SECONDS" "$N_ROWS" "$GPC" "$c" <<'PY'
import json, os, sys, glob
out, limit, elapsed, n_rows, gpc, c = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
rate = json.load(open(os.path.join(out, "smoke", c, "smoke_report.json")))["seconds_per_episode"]
done = len(glob.glob(os.path.join(out, c, "episodes", "row_*.json")))
need = rate * (n_rows - done) / gpc; remaining = limit - elapsed - 900
print(f"  {c}: {rate:.1f} s/episode, {done} done -> {need / 3600:.2f} h on {gpc} GPUs; {remaining / 3600:.2f} h remain")
if need > remaining: print("STOP: projected runtime exceeds the wall limit -- resubmit (resumable)"); sys.exit(6)
PY
PIDS=()
for (( s=0; s<GPC; s++ )); do
  CUDA_VISIBLE_DEVICES=$s $EVALUATE --condition "$c" --mode full --shard "$s/$GPC" > "$OUT/logs/full_${c}_shard${s}.log" 2>&1 & PIDS+=($!)
done
FAIL=0; for i in "${!PIDS[@]}"; do wait "${PIDS[$i]}" || { echo "full run FAILED: $c shard $i"; FAIL=1; }; done
tail -n 1 "$OUT"/logs/full_${c}_shard*.log
[ "$FAIL" -ne 0 ] && { echo "FULL RUN FAILED; re-submit to resume"; exit 1; }
n=$(ls "$OUT/$c/episodes" | wc -l); echo "$c: $n rows"; [ "$n" -eq "$N_ROWS" ] || { echo "STOP: $c has $n rows"; exit 4; }
echo "WORKER COMPLETE $c $(date)"
