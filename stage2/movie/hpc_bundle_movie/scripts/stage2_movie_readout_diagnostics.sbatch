#!/bin/bash
#SBATCH --job-name=s2_movie_readout_diag
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:6
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=04:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/logs/slurm_%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/logs/slurm_%x_%j.err
# Read-out diagnostics after Job M-E (user 2026-09-13: "run diagnostics 1 and 2 right after M-E finishes and generate a
# report"): D2 teacher-prefix read-out + D1 attribute-swap probe for the six official-1000 conditions, one condition per
# GPU, with CPU phases for the Bayesian teacher rollouts on the official rows and the reference-posterior oracle.
# Phases: 0 checks -> A [GPU prefix on synthetic rows | CPU teacher rollouts] -> B [GPU prefix on official rows | CPU
# oracle] -> C GPU attribute swap -> D report.  Every part resumes (rows already written are skipped): re-submit on timeout.
#   sbatch --dependency=afterok:<M-E job id> /path/to/REPO_ROOT/scripts/stage2_movie_readout_diagnostics.sbatch

set -euo pipefail
ENV=/path/to/conda/envs/mtp_circuit_train
export PATH="$ENV/bin:$PATH"
PYTHON="$ENV/bin/python"
BUNDLE=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie
DIAG=$BUNDLE/evaluation/diagnostics
CONFIG=$DIAG/configs/readout_diagnostics.yaml
OUT=$BUNDLE/outputs/stage2_movie/readout_diagnostics_seed0
OFFICIAL_OUT=$BUNDLE/outputs/stage2_movie/eval_official1000_6cond_seed0
PROBE="$PYTHON evaluation/diagnostics/readout_probes.py --config $CONFIG"
CONDS=(base elbo_eig_student elbo_random_student elbo_unc_student particle_bayes_eig_student llama31_70b_student)
ADAPTERS=(
  "$BUNDLE/outputs/stage2_movie/elbo_eig_llama31_8b_lora_seed0/adapter_final"
  "$BUNDLE/outputs/stage2_movie/elbo_random_llama31_8b_lora_seed0/adapter_final"
  "$BUNDLE/outputs/stage2_movie/elbo_unc_llama31_8b_lora_seed0/adapter_final"
  "$BUNDLE/outputs/stage2_movie/particle_bayes_eig_llama31_8b_lora_seed0/adapter_final"
  "$BUNDLE/outputs/stage2_movie/llama31_70b_instruct_llama31_8b_lora_seed0/adapter_final"
)
cd "$BUNDLE"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 MTP_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p "$OUT/logs"

echo "job $SLURM_JOB_ID on $(hostname) start $(date)  python=$PYTHON"
"$PYTHON" -c "import torch,transformers,peft; print('torch',torch.__version__,'cuda',torch.version.cuda,'transformers',transformers.__version__,'peft',peft.__version__)"

# 0. inputs: M-E complete, frozen hashes, adapters unchanged
test -f "$OFFICIAL_OUT/overall_results.json" || { echo "STOP: official evaluation not complete ($OFFICIAL_OUT/overall_results.json missing)"; exit 3; }
echo "official evaluation complete: OK"
sha256sum --quiet -c data/movie_recommendation/frozen/movie_pre_job_d_v1_sha256.txt && echo "frozen v1: OK"
for AD in "${ADAPTERS[@]}"; do
  sha256sum --quiet -c "$AD/../adapter_final_sha256.txt" && echo "adapter hash OK: $AD"
done
nvidia-smi
"$PYTHON" - <<'PY'
import torch
assert torch.cuda.is_available() and torch.cuda.device_count() == 6, torch.cuda.device_count()
PY
"$PYTHON" evaluation/diagnostics/preflight_readout.py --config "$CONFIG" --skip-pytest --report "$OUT/logs/preflight_in_job_${SLURM_JOB_ID}.md"

run_gpu_part () {   # $1 = part ; runs all six conditions in parallel, one per GPU, waits, fails on any error
  local part=$1; local PIDS=(); local FAIL=0
  for k in "${!CONDS[@]}"; do
    c=${CONDS[$k]}
    CUDA_VISIBLE_DEVICES=$k $PROBE --part "$part" --condition "$c" --device cuda > "$OUT/logs/${part}_${c}.log" 2>&1 &
    PIDS+=($!)
  done
  for k in "${!PIDS[@]}"; do wait "${PIDS[$k]}" || { echo "$part FAILED: ${CONDS[$k]}"; FAIL=1; }; done
  tail -n 1 "$OUT"/logs/${part}_*.log
  return $FAIL
}

# A. GPU: teacher-prefix read-out on the synthetic rows  ||  CPU: Bayesian teachers rolled out on the official rows
echo "phase A start $(date)"
OMP_NUM_THREADS=1 $PROBE --part teacher_rollouts --workers 22 > "$OUT/logs/teacher_rollouts.log" 2>&1 &
ROLL=$!
run_gpu_part prefix || { echo "phase A prefix FAILED"; wait $ROLL || true; exit 2; }
wait $ROLL || { echo "teacher rollouts FAILED"; tail -n 5 "$OUT/logs/teacher_rollouts.log"; exit 2; }
tail -n 6 "$OUT/logs/teacher_rollouts.log"

# B. CPU: reference-posterior oracle (teacher prefixes + the students' own official transcripts)  ||  GPU: prefix on the official rows
echo "phase B start $(date)"
$PROBE --part oracle --workers 8 > "$OUT/logs/oracle.log" 2>&1 &
ORC=$!
run_gpu_part prefix || { echo "phase B prefix FAILED"; wait $ORC || true; exit 2; }
wait $ORC || { echo "oracle FAILED"; tail -n 5 "$OUT/logs/oracle.log"; exit 2; }
tail -n 3 "$OUT/logs/oracle.log"

# C. GPU: attribute-swap probe
echo "phase C start $(date)"
run_gpu_part swap || { echo "phase C swap FAILED"; exit 2; }

# D. report
echo "phase D start $(date)"
"$PYTHON" evaluation/diagnostics/readout_report.py --config "$CONFIG" > "$OUT/logs/report.log"
tail -n 25 "$OUT/logs/report.log"
"$PYTHON" -m pip list --format=freeze 2>/dev/null > "$OUT/environment.txt" || true
echo "READOUT DIAGNOSTICS COMPLETE $(date)"
