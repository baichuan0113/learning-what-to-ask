#!/bin/bash
#SBATCH --job-name=s2_circuit_e4_official300_4cond
#SBATCH --partition=short
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage2/circuit/hpc_bundle/eval_4cond/logs/slurm_%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage2/circuit/hpc_bundle/eval_4cond/logs/slurm_%x_%j.err
# Job E4 (base-vs-ELBO+EIG plan section 33; layout follows E70): official-300 Circuit Decoding evaluation of FOUR
# conditions under ONE frozen evaluator: Base / 8B<-ELBO+Random (D2) / 8B<-ELBO+EIG (D1) / 8B<-Exact-Bayes+EIG (D3).
# Base and ELBO+EIG episodes are REUSED from E70 (Slurm 519561; evaluator code byte-identical; row-for-row == Slurm 516651):
# eval_4cond/reuse_conditions.py verifies + copies them, and the fresh in-job smoke rows of both conditions must reproduce
# the reused rows exactly before the long runs start.  Only the two new students consume GPU episodes:
# GPU 0 = ELBO+Random student, GPU 1 = Exact-Bayes+EIG student (~300 x 26 s = ~2 h 10 min each, in parallel; resumable per
# episode -- re-submit the same script after a timeout).  `short` partition: 4 h max, 2 GPUs, 1 running job per user.
# The human submits this manually:
#   sbatch /path/to/REPO_ROOT/scripts/stage2_circuit_eval_4cond_official300.sbatch

set -euo pipefail
ENV=/path/to/conda/envs/mtp_circuit_train
export PATH="$ENV/bin:$PATH"
PYTHON="$ENV/bin/python"
BUNDLE=/path/to/REPO_ROOT/stage2/circuit/hpc_bundle
E4=$BUNDLE/eval_4cond
CONFIG=$BUNDLE/evaluation/configs/official300_4cond.yaml
OUT=$BUNDLE/outputs/stage2_circuit/eval_official300_4cond_seed0
AD_D1=$BUNDLE/outputs/stage2_circuit/elbo_eig_llama31_8b_lora_seed0/adapter_final
AD_D2=$BUNDLE/outputs/stage2_circuit/elbo_random_llama31_8b_lora_seed0/adapter_final
AD_D3=$BUNDLE/outputs/stage2_circuit/exact_bayes_eig_llama31_8b_lora_seed0/adapter_final
SCRIPT=$E4/scripts/stage2_circuit_eval_4cond_official300.sbatch
EVALUATE="$PYTHON evaluation/evaluate_official_circuit.py --config $CONFIG"
cd "$BUNDLE"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 MTP_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-16} / 2 ))
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8

echo "job $SLURM_JOB_ID on $(hostname) start $(date)  python=$PYTHON"
"$PYTHON" -c "import torch,transformers,peft,scipy; print('torch',torch.__version__,'cuda',torch.version.cuda,'transformers',transformers.__version__,'peft',peft.__version__)"

# 1. frozen manifest / prompt / parser / SFT hashes (fails before any GPU work on a mismatch)
sha256sum --quiet -c data/circuit_decoding/frozen/circuit_pre_job_d_v1_sha256.txt && echo "frozen v1 (manifest, prompts, parser, SFT data): OK"
echo "a4852bcb6c8fc1461e86a358cea5f433d304d15a0558fd63f50ba20713f9fef8  data/circuit_decoding/official_test_manifest.json" | sha256sum --quiet -c && echo "official manifest hash: OK"

# 2. adapters: D1 (ELBO+EIG, evaluated in 516651/519561), D2 (ELBO+Random), D3 (Exact-Bayes+EIG); hashes frozen by the preflight
for AD in "$AD_D1" "$AD_D2" "$AD_D3"; do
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
assert n == 2, f"expected exactly 2 visible GPUs, got {n}"
for i in range(n):
    p = torch.cuda.get_device_properties(i); print(f"gpu[{i}] {p.name} {p.total_memory/2**30:.0f} GiB")
PY

# 4. immutability + in-job preflight (CPU; pytest already run on the login node)
if [ -f "$OUT/overall_results.json" ]; then echo "STOP: $OUT already complete"; exit 3; fi
mkdir -p "$OUT/logs"
"$PYTHON" eval_4cond/preflight_4cond.py --config "$CONFIG" --slurm-script "$SCRIPT" \
    --report "$OUT/logs/preflight_in_job_${SLURM_JOB_ID}.md" --allow-partial-output --skip-pytest

# 5. smoke (4 official rows per condition, all FOUR conditions): GPU 0 = base -> ELBO+EIG, GPU 1 = ELBO+Random -> Exact-Bayes+EIG
( CUDA_VISIBLE_DEVICES=0 $EVALUATE --condition base --mode smoke > "$OUT/logs/smoke_base.log" 2>&1 && \
  CUDA_VISIBLE_DEVICES=0 $EVALUATE --condition elbo_eig_student --mode smoke > "$OUT/logs/smoke_elbo_eig_student.log" 2>&1 ) &
P0=$!
( CUDA_VISIBLE_DEVICES=1 $EVALUATE --condition elbo_random_student --mode smoke > "$OUT/logs/smoke_elbo_random_student.log" 2>&1 && \
  CUDA_VISIBLE_DEVICES=1 $EVALUATE --condition exact_bayes_eig_student --mode smoke > "$OUT/logs/smoke_exact_bayes_eig_student.log" 2>&1 ) &
P1=$!
S0=0; S1=0; wait $P0 || S0=$?; wait $P1 || S1=$?
tail -n 2 "$OUT"/logs/smoke_*.log
if [ "$S0" -ne 0 ] || [ "$S1" -ne 0 ]; then echo "SMOKE FAILED (gpu0 chain=$S0 gpu1 chain=$S1) -- aborting"; exit 2; fi
echo "smoke PASS for all four conditions $(date)"

# 6. reuse base + ELBO+EIG from E70: verify -> copy (idempotent) -> fresh smoke rows must equal the reused rows
"$PYTHON" eval_4cond/reuse_conditions.py --config "$CONFIG" --mode copy --report "$OUT/logs/reuse_copy_${SLURM_JOB_ID}.json"
"$PYTHON" eval_4cond/reuse_conditions.py --config "$CONFIG" --mode smoke-check --report "$OUT/logs/reuse_smoke_check_${SLURM_JOB_ID}.json" || {
  echo "REUSE SMOKE CHECK FAILED: this node/environment does not reproduce the E70 rows -> drop the reuse block and rerun all four conditions"; exit 5; }
echo "reuse of base + elbo_eig_student verified $(date)"

# 7. full runs for the two NEW students only (resumable per episode): GPU 0 = ELBO+Random, GPU 1 = Exact-Bayes+EIG
CUDA_VISIBLE_DEVICES=0 $EVALUATE --condition elbo_random_student --mode full > "$OUT/logs/full_elbo_random_student.log" 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=1 $EVALUATE --condition exact_bayes_eig_student --mode full > "$OUT/logs/full_exact_bayes_eig_student.log" 2>&1 &
P1=$!
S0=0; S1=0; wait $P0 || S0=$?; wait $P1 || S1=$?
tail -n 2 "$OUT"/logs/full_*.log
if [ "$S0" -ne 0 ] || [ "$S1" -ne 0 ]; then echo "FULL RUN FAILED (elbo_random=$S0 exact_bayes_eig=$S1); re-submit to resume"; exit 1; fi

# 8. exactly 300 completed rows per condition (reused + new)
for c in base elbo_random_student elbo_eig_student exact_bayes_eig_student; do
  n=$(wc -l < "$OUT/$c/trajectories.jsonl"); echo "$c: $n rows"; [ "$n" -eq 300 ] || { echo "STOP: $c has $n rows"; exit 4; }
done

# 9. paired metrics (all 6 pairs) + report (CPU) + environment + final summary document
"$PYTHON" evaluation/compare_multi_conditions.py --config "$CONFIG"
"$PYTHON" evaluation/report_multi_evaluation.py --config "$CONFIG" > "$OUT/logs/report.log"
"$PYTHON" -m pip list --format=freeze 2>/dev/null > "$OUT/environment.txt" || true
"$PYTHON" eval_4cond/write_4cond_summary.py
echo "E4 COMPLETE $(date)"
