#!/bin/bash
#SBATCH --job-name=s2_movie_g1_v2_gate_syn200
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:6
#SBATCH --cpus-per-task=48
#SBATCH --mem=256G
#SBATCH --time=06:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/logs/slurm_%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/logs/slurm_%x_%j.err
# Job M-G1 (v2 plan D10, stage 1): the 200-row synthetic_test gate for the ELBO+EIG v2 student -- three conditions
# under the v2 evaluator (base_v2 / elbo_eig_student_v2 under the v2 prompt, elbo_eig_student under the v1 prompt), TWO
# GPUs per condition (user 2026-09-14: "try 2 gpu each"): the rows of a condition are split by row_idx parity between two
# shard processes (--shard k/2), each with its own model copy on its own GPU; a CPU finalize step merges the episode files.
# 4-row smoke (one GPU per condition) -> projection -> 200 rows -> finalize -> paired comparison + report + gate verdict.
# Resumable per episode.  Submit afterok on the M-D2-1 training job; the in-job preflight re-checks the adapter.
#   sbatch --dependency=afterok:<M-D2-1> /path/to/REPO_ROOT/scripts/stage2_movie_v2_gate1_synthetic200.sbatch

set -euo pipefail
ENV=/path/to/conda/envs/mtp_circuit_train
export PATH="$ENV/bin:$PATH"
PYTHON="$ENV/bin/python"
BUNDLE=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie
V2=$BUNDLE/evaluation/official_v2
CONFIG=$V2/configs/gate1_synthetic200.yaml
OUT=$BUNDLE/outputs/stage2_movie/v2_gate1_synthetic200_seed0
SCRIPT=$BUNDLE/scripts/stage2_movie_v2_gate1_synthetic200.sbatch
EVALUATE="$PYTHON evaluation/official_v2/evaluate_official_movie.py --config $CONFIG"
CONDS=(base_v2 elbo_eig_student_v2 elbo_eig_student)
GPC=2                      # GPUs (shards) per condition
ADAPTERS=(
  "$BUNDLE/outputs/stage2_movie/elbo_eig_v2_llama31_8b_lora_seed0/adapter_final"
  "$BUNDLE/outputs/stage2_movie/elbo_eig_llama31_8b_lora_seed0/adapter_final"
)
N_ROWS=200
WALL_LIMIT_S=21600
cd "$BUNDLE"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 MTP_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-48} / 6 )) MKL_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-48} / 6 )) OPENBLAS_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-48} / 6 ))

echo "job $SLURM_JOB_ID on $(hostname) start $(date)  python=$PYTHON"
"$PYTHON" -c "import torch,transformers,peft,scipy; print('torch',torch.__version__,'cuda',torch.version.cuda,'transformers',transformers.__version__,'peft',peft.__version__)"

# 1. frozen sets + adapters (fail before any GPU work)
sha256sum --quiet -c data/movie_recommendation/frozen/movie_pre_job_d_v1_sha256.txt && echo "frozen v1: OK"
sha256sum --quiet -c data/movie_recommendation/frozen/movie_v2_sft_sha256.txt && echo "frozen v2 sft: OK"
for AD in "${ADAPTERS[@]}"; do
  test -f "$AD/adapter_model.safetensors" && test -f "$AD/adapter_config.json" && echo "adapter: OK ($AD)"
  grep -q "TRAINING COMPLETE" "$AD/../training_report.md" && echo "  training report: COMPLETE"
  sha256sum --quiet -c "$AD/../adapter_final_sha256.txt" && echo "  adapter hash: OK (unchanged since frozen)"
done

# 2. GPUs
nvidia-smi
"$PYTHON" - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA unavailable"
n = torch.cuda.device_count()
assert n == 6, f"expected exactly 6 visible GPUs, got {n}"
PY

# 3. in-job preflight (CPU; pytest already run on the login node)
if [ -f "$OUT/overall_results.json" ]; then echo "STOP: $OUT already complete"; exit 3; fi
mkdir -p "$OUT/logs"
"$PYTHON" evaluation/official_v2/preflight_v2.py --config "$CONFIG" --slurm-script "$SCRIPT" \
    --report "$OUT/logs/preflight_in_job_${SLURM_JOB_ID}.md" --allow-partial-output --skip-pytest

# 4. smoke (4 rows per condition, one GPU per condition)
PIDS=()
for k in "${!CONDS[@]}"; do
  c=${CONDS[$k]}
  CUDA_VISIBLE_DEVICES=$(( k * GPC )) $EVALUATE --condition "$c" --mode smoke > "$OUT/logs/smoke_$c.log" 2>&1 &
  PIDS+=($!)
done
FAIL=0
for k in "${!PIDS[@]}"; do wait "${PIDS[$k]}" || { echo "smoke FAILED: ${CONDS[$k]}"; FAIL=1; }; done
tail -n 2 "$OUT"/logs/smoke_*.log
if [ "$FAIL" -ne 0 ]; then echo "SMOKE FAILED -- aborting before the long runs"; exit 2; fi
echo "smoke PASS for all conditions $(date)"

# 5. wall-time projection from the measured smoke rate
"$PYTHON" - "$OUT" "$WALL_LIMIT_S" "$SECONDS" "$N_ROWS" "$GPC" "${CONDS[@]}" <<'PY'
import json, os, sys, glob
out, limit, elapsed, n_rows, gpc, conds = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6:]
rates = {c: json.load(open(os.path.join(out, "smoke", c, "smoke_report.json")))["seconds_per_episode"] for c in conds}
done = {c: len(glob.glob(os.path.join(out, c, "episodes", "row_*.json"))) for c in conds}
need = max(rates[c] * (n_rows - done[c]) / gpc for c in conds)
remaining = limit - elapsed - 900
for c in conds:
    print(f"  {c:<24} {rates[c]:6.1f} s/episode  {done[c]:4d} rows already complete  -> {rates[c] * (n_rows - done[c]) / gpc / 3600:5.2f} h on {gpc} GPUs")
print(f"projection: slowest condition needs {need / 3600:.2f} h; {remaining / 3600:.2f} h remain in the allocation")
if need > remaining:
    print("STOP: projected runtime exceeds the wall limit -- resubmit (resumable)"); sys.exit(6)
PY

# 6. full runs: GPC shards per condition, one per GPU (resumable per episode; shards split rows by row_idx parity)
PIDS=(); LABELS=()
for k in "${!CONDS[@]}"; do
  c=${CONDS[$k]}
  for (( s=0; s<GPC; s++ )); do
    CUDA_VISIBLE_DEVICES=$(( k * GPC + s )) $EVALUATE --condition "$c" --mode full --shard "$s/$GPC" > "$OUT/logs/full_${c}_shard${s}.log" 2>&1 &
    PIDS+=($!); LABELS+=("$c shard $s")
  done
done
FAIL=0
for i in "${!PIDS[@]}"; do wait "${PIDS[$i]}" || { echo "full run FAILED: ${LABELS[$i]}"; FAIL=1; }; done
tail -n 1 "$OUT"/logs/full_*_shard*.log
if [ "$FAIL" -ne 0 ]; then echo "FULL RUN FAILED; re-submit the same script to resume"; exit 1; fi
# 6b. finalize each condition (CPU: merge the episode files -> trajectories.jsonl + metrics.json)
for c in "${CONDS[@]}"; do
  $EVALUATE --condition "$c" --mode finalize > "$OUT/logs/finalize_$c.log" 2>&1 || { echo "finalize FAILED: $c"; tail -n 3 "$OUT/logs/finalize_$c.log"; exit 1; }
  n=$(wc -l < "$OUT/$c/trajectories.jsonl"); echo "$c: $n rows"; [ "$n" -eq "$N_ROWS" ] || { echo "STOP: $c has $n rows"; exit 4; }
done

# 7. paired metrics + report + gate verdict (CPU)
"$PYTHON" evaluation/official_v2/compare_multi_conditions.py --config "$CONFIG"
"$PYTHON" evaluation/official_v2/report_multi_evaluation.py --config "$CONFIG" > "$OUT/logs/report.log"
"$PYTHON" evaluation/official_v2/gate_verdict.py --config "$CONFIG"
"$PYTHON" -m pip list --format=freeze 2>/dev/null > "$OUT/environment.txt" || true
echo "M-G1 COMPLETE $(date)"
