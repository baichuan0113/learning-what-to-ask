#!/bin/bash
#SBATCH --job-name=s2_movie_e_official1000_6cond
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:6
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=10:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/logs/slurm_%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/logs/slurm_%x_%j.err
# Job M-E (movie plan sections 18, 20): official-1000 Movie Recommendation evaluation of SIX conditions under ONE frozen
# evaluator: Base / 8B<-ELBO+EIG (D1) / 8B<-ELBO+Random (D2) / 8B<-ELBO+Uncertainty (D3) / 8B<-Particle-Bayes+EIG (D4) /
# 8B<-Llama-3.1-70B-Instruct (D5).  One condition per GPU (CUDA_VISIBLE_DEVICES=k), ~1000 x 20 s = ~5.6 h each, in parallel;
# resumable per episode -- re-submit the same script after a timeout.  Reference-posterior EIG diagnostics run inside the
# evaluator (CPU, per episode).  Layout mirrors circuit eval_4cond/scripts/stage2_circuit_eval_4cond_official300.sbatch
# (without the reuse block).  Submit only after evaluation/official/preflight_official1000.py prints READY FOR SBATCH:
#   sbatch /path/to/REPO_ROOT/scripts/stage2_movie_eval_6cond_official1000.sbatch

set -euo pipefail
ENV=/path/to/conda/envs/mtp_circuit_train
export PATH="$ENV/bin:$PATH"
PYTHON="$ENV/bin/python"
BUNDLE=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie
OFFICIAL=$BUNDLE/evaluation/official
CONFIG=$OFFICIAL/configs/official1000_6cond.yaml
OUT=$BUNDLE/outputs/stage2_movie/eval_official1000_6cond_seed0
SCRIPT=$BUNDLE/scripts/stage2_movie_eval_6cond_official1000.sbatch
EVALUATE="$PYTHON evaluation/official/evaluate_official_movie.py --config $CONFIG"
CONDS=(base elbo_eig_student elbo_random_student elbo_unc_student particle_bayes_eig_student llama31_70b_student)
ADAPTERS=(
  "$BUNDLE/outputs/stage2_movie/elbo_eig_llama31_8b_lora_seed0/adapter_final"
  "$BUNDLE/outputs/stage2_movie/elbo_random_llama31_8b_lora_seed0/adapter_final"
  "$BUNDLE/outputs/stage2_movie/elbo_unc_llama31_8b_lora_seed0/adapter_final"
  "$BUNDLE/outputs/stage2_movie/particle_bayes_eig_llama31_8b_lora_seed0/adapter_final"
  "$BUNDLE/outputs/stage2_movie/llama31_70b_instruct_llama31_8b_lora_seed0/adapter_final"
)
WALL_LIMIT_S=36000
cd "$BUNDLE"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 MTP_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-32} / 6 ))     # six evaluator processes share the node's CPUs (diagnostics)
export MKL_NUM_THREADS=$OMP_NUM_THREADS OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8

echo "job $SLURM_JOB_ID on $(hostname) start $(date)  python=$PYTHON  omp=$OMP_NUM_THREADS"
"$PYTHON" -c "import torch,transformers,peft,scipy; print('torch',torch.__version__,'cuda',torch.version.cuda,'transformers',transformers.__version__,'peft',peft.__version__,'scipy',scipy.__version__)"

# 1. frozen manifest / prompt / parser / SFT hashes (fails before any GPU work on a mismatch)
sha256sum --quiet -c data/movie_recommendation/frozen/movie_pre_job_d_v1_sha256.txt && echo "frozen v1 (manifest, prompts, parser, SFT data): OK"
echo "41c5a8172ae86ed3b3f1c02532ba38cc091b42f0e383924868f5dadf0ae6a17b  data/movie_recommendation/official_test_manifest.json" | sha256sum --quiet -c && echo "official manifest hash: OK"

# 2. adapters D1..D5: present, training report COMPLETE, hashes unchanged since frozen by the preflight
for AD in "${ADAPTERS[@]}"; do
  test -f "$AD/adapter_model.safetensors" && test -f "$AD/adapter_config.json" && echo "adapter: OK ($AD)"
  grep -q "TRAINING COMPLETE" "$AD/../training_report.md" && echo "  training report: COMPLETE"
  sha256sum --quiet -c "$AD/../adapter_final_sha256.txt" && echo "  adapter hash: OK (unchanged since frozen)"
done

# 3. GPUs
nvidia-smi
"$PYTHON" - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA unavailable"
n = torch.cuda.device_count()
assert n == 6, f"expected exactly 6 visible GPUs, got {n}"
for i in range(n):
    p = torch.cuda.get_device_properties(i); print(f"gpu[{i}] {p.name} {p.total_memory/2**30:.0f} GiB")
PY

# 4. immutability + in-job preflight (CPU; pytest already run on the login node)
if [ -f "$OUT/overall_results.json" ]; then echo "STOP: $OUT already complete"; exit 3; fi
mkdir -p "$OUT/logs"
"$PYTHON" evaluation/official/preflight_official1000.py --config "$CONFIG" --slurm-script "$SCRIPT" \
    --report "$OUT/logs/preflight_in_job_${SLURM_JOB_ID}.md" --allow-partial-output --skip-pytest

# 5. smoke (4 official rows per condition, all SIX conditions, one per GPU)
PIDS=()
for k in "${!CONDS[@]}"; do
  c=${CONDS[$k]}
  CUDA_VISIBLE_DEVICES=$k $EVALUATE --condition "$c" --mode smoke > "$OUT/logs/smoke_$c.log" 2>&1 &
  PIDS+=($!)
done
FAIL=0
for k in "${!PIDS[@]}"; do wait "${PIDS[$k]}" || { echo "smoke FAILED: ${CONDS[$k]}"; FAIL=1; }; done
tail -n 2 "$OUT"/logs/smoke_*.log
if [ "$FAIL" -ne 0 ]; then echo "SMOKE FAILED -- aborting before the long runs"; exit 2; fi
echo "smoke PASS for all six conditions $(date)"

# 6. wall-time projection from the measured smoke rate (plan 18.5): abort if the slowest condition cannot finish
"$PYTHON" - "$OUT" "$WALL_LIMIT_S" "$SECONDS" "${CONDS[@]}" <<'PY'
import json, os, sys, glob
out, limit, elapsed, conds = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4:]
rates = {c: json.load(open(os.path.join(out, "smoke", c, "smoke_report.json")))["seconds_per_episode"] for c in conds}
done = {c: len(glob.glob(os.path.join(out, c, "episodes", "row_*.json"))) for c in conds}
need = max(rates[c] * (1000 - done[c]) for c in conds)
remaining = limit - elapsed - 900          # 15 min reserve for compare / report
for c in conds:
    print(f"  {c:<28} {rates[c]:6.1f} s/episode  {done[c]:4d} rows already complete  -> {rates[c] * (1000 - done[c]) / 3600:5.2f} h")
print(f"projection: slowest condition needs {need / 3600:.2f} h; {remaining / 3600:.2f} h remain in the allocation")
if need > remaining:
    print("STOP: projected runtime exceeds the wall limit -- resubmit (resumable) or use the fallback layout"); sys.exit(6)
PY

# 7. full runs: all six conditions in parallel, one per GPU (resumable per episode)
PIDS=()
for k in "${!CONDS[@]}"; do
  c=${CONDS[$k]}
  CUDA_VISIBLE_DEVICES=$k $EVALUATE --condition "$c" --mode full > "$OUT/logs/full_$c.log" 2>&1 &
  PIDS+=($!)
done
FAIL=0
for k in "${!PIDS[@]}"; do wait "${PIDS[$k]}" || { echo "full run FAILED: ${CONDS[$k]}"; FAIL=1; }; done
tail -n 2 "$OUT"/logs/full_*.log
if [ "$FAIL" -ne 0 ]; then echo "FULL RUN FAILED; re-submit the same script to resume"; exit 1; fi

# 8. exactly 1000 completed rows per condition
for c in "${CONDS[@]}"; do
  n=$(wc -l < "$OUT/$c/trajectories.jsonl"); echo "$c: $n rows"; [ "$n" -eq 1000 ] || { echo "STOP: $c has $n rows"; exit 4; }
done

# 9. paired metrics (all 15 pairs + key contrasts) + report (CPU) + environment
"$PYTHON" evaluation/official/compare_multi_conditions.py --config "$CONFIG"
"$PYTHON" evaluation/official/report_multi_evaluation.py --config "$CONFIG" > "$OUT/logs/report.log"
"$PYTHON" -m pip list --format=freeze 2>/dev/null > "$OUT/environment.txt" || true
echo "M-E COMPLETE $(date)"
