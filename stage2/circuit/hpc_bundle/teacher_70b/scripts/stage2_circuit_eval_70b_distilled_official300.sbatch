#!/bin/bash
#SBATCH --job-name=s2_circuit_e70_official300
#SBATCH --partition=short
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage2/circuit/hpc_bundle/teacher_70b/logs/slurm_%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage2/circuit/hpc_bundle/teacher_70b/logs/slurm_%x_%j.err
# Job E70 (70B plan sections 28-30, 39): official-300 Circuit Decoding evaluation of THREE conditions under ONE frozen
# evaluator: Base Llama-3.1-8B-Instruct, the existing ELBO+EIG-distilled 8B, the new 70B-distilled 8B.
# The evaluator code was generalised to N conditions (its hash changed), so all three are (re)run under one config
# (plan sec 28: "otherwise rerun all three under one frozen configuration").  2 x A100 as in the frozen evaluator:
# GPU 0 runs base then the 70B-distilled student, GPU 1 runs the ELBO+EIG student.  Resumable per episode.
# `short` partition (4 h): GPU 0 chain ~1 h + ~2.2 h, GPU 1 ~2.2 h (Slurm 516651 timings); per-episode resume if it times out.
#   sbatch --dependency=afterok:<S70> teacher_70b/scripts/stage2_circuit_eval_70b_distilled_official300.sbatch

set -euo pipefail
ENV=/path/to/conda/envs/mtp_circuit_train
export PATH="$ENV/bin:$PATH"
PYTHON="$ENV/bin/python"
BUNDLE=/path/to/REPO_ROOT/stage2/circuit/hpc_bundle
T70=$BUNDLE/teacher_70b
CONFIG=$BUNDLE/evaluation/configs/official300_base_elboeig_70bdistill.yaml
OUT=$BUNDLE/outputs/stage2_circuit/eval_official300_base_elboeig_70bdistill_seed0
AD_ELBO=$BUNDLE/outputs/stage2_circuit/elbo_eig_llama31_8b_lora_seed0/adapter_final
AD_70B=$BUNDLE/outputs/stage2_circuit/llama31_70b_instruct_teacher_llama31_8b_lora_seed0/adapter_final
SCRIPT=$T70/scripts/stage2_circuit_eval_70b_distilled_official300.sbatch
cd "$BUNDLE"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 MTP_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-16} / 2 ))
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8

echo "job $SLURM_JOB_ID on $(hostname) start $(date)  python=$PYTHON"
"$PYTHON" -c "import torch,transformers,peft,scipy; print('torch',torch.__version__,'cuda',torch.version.cuda,'transformers',transformers.__version__,'peft',peft.__version__)"

# 1. frozen manifest / prompt / parser / 70B SFT hashes (fails before any GPU work on a mismatch)
sha256sum --quiet -c data/circuit_decoding/frozen/circuit_pre_job_d_v1_sha256.txt && echo "frozen v1 (manifest, prompts, parser): OK"
sha256sum --quiet -c data/circuit_decoding/frozen/circuit_70b_teacher_sft_v1_sha256.txt && echo "frozen circuit_70b_teacher_sft_v1: OK"
echo "a4852bcb6c8fc1461e86a358cea5f433d304d15a0558fd63f50ba20713f9fef8  data/circuit_decoding/official_test_manifest.json" | sha256sum --quiet -c && echo "official manifest hash: OK"

# 2. adapters: ELBO+EIG = existing frozen adapter, 70B-distilled = newly frozen adapter (plan section 39)
for AD in "$AD_ELBO" "$AD_70B"; do
  test -f "$AD/adapter_model.safetensors" && test -f "$AD/adapter_config.json" && echo "adapter: OK ($AD)"
  grep -q "TRAINING COMPLETE" "$AD/../training_report.md" && echo "  training report: COMPLETE"
done
sha256sum --quiet -c "$AD_70B/../adapter_final_sha256.txt" && echo "70B-distilled adapter hash: OK (unchanged since S70 froze it)"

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

# 4. immutability + preflight
if [ -f "$OUT/overall_results.json" ]; then echo "STOP: $OUT already complete"; exit 3; fi
mkdir -p "$OUT/logs"
"$PYTHON" teacher_70b/preflight_e70.py --config "$CONFIG" --slurm-script "$SCRIPT" \
    --report "$OUT/logs/preflight_in_job_${SLURM_JOB_ID}.md" --allow-partial-output

# 5. smoke (4 official rows per condition); abort before the full run on failure
CUDA_VISIBLE_DEVICES=0 "$PYTHON" evaluation/evaluate_official_circuit.py --config "$CONFIG" --condition base             --mode smoke > "$OUT/logs/smoke_base.log" 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=1 "$PYTHON" evaluation/evaluate_official_circuit.py --config "$CONFIG" --condition elbo_eig_student --mode smoke > "$OUT/logs/smoke_elbo_eig_student.log" 2>&1 &
P1=$!
S0=0; S1=0; wait $P0 || S0=$?; wait $P1 || S1=$?
CUDA_VISIBLE_DEVICES=0 "$PYTHON" evaluation/evaluate_official_circuit.py --config "$CONFIG" --condition llama31_70b_distilled_student --mode smoke > "$OUT/logs/smoke_llama31_70b_distilled_student.log" 2>&1 || S2=$?
S2=${S2:-0}
tail -n 2 "$OUT"/logs/smoke_*.log
if [ "$S0" -ne 0 ] || [ "$S1" -ne 0 ] || [ "$S2" -ne 0 ]; then echo "SMOKE FAILED (base=$S0 elbo=$S1 70b=$S2) -- aborting"; exit 2; fi
echo "smoke PASS for all three conditions $(date)"

# 6. full run: GPU 0 = base then 70B-distilled student; GPU 1 = ELBO+EIG student (all resumable)
( CUDA_VISIBLE_DEVICES=0 "$PYTHON" evaluation/evaluate_official_circuit.py --config "$CONFIG" --condition base --mode full > "$OUT/logs/full_base.log" 2>&1 && \
  CUDA_VISIBLE_DEVICES=0 "$PYTHON" evaluation/evaluate_official_circuit.py --config "$CONFIG" --condition llama31_70b_distilled_student --mode full > "$OUT/logs/full_llama31_70b_distilled_student.log" 2>&1 ) &
P0=$!
CUDA_VISIBLE_DEVICES=1 "$PYTHON" evaluation/evaluate_official_circuit.py --config "$CONFIG" --condition elbo_eig_student --mode full > "$OUT/logs/full_elbo_eig_student.log" 2>&1 &
P1=$!
S0=0; S1=0; wait $P0 || S0=$?; wait $P1 || S1=$?
tail -n 2 "$OUT"/logs/full_*.log
if [ "$S0" -ne 0 ] || [ "$S1" -ne 0 ]; then echo "FULL RUN FAILED (gpu0 chain=$S0 elbo=$S1); re-submit to resume"; exit 1; fi

# 7. exactly 300 completed rows per condition
for c in base elbo_eig_student llama31_70b_distilled_student; do
  n=$(wc -l < "$OUT/$c/trajectories.jsonl"); echo "$c: $n rows"; [ "$n" -eq 300 ] || { echo "STOP: $c has $n rows"; exit 4; }
done

# 8. paired metrics + reports (CPU) + final summary document
"$PYTHON" evaluation/compare_multi_conditions.py --config "$CONFIG"
"$PYTHON" evaluation/report_multi_evaluation.py --config "$CONFIG" > "$OUT/logs/report.log"
"$PYTHON" -m pip list --format=freeze 2>/dev/null > "$OUT/environment.txt" || true
"$PYTHON" teacher_70b/write_70b_summary.py
echo "E70 COMPLETE $(date)"
