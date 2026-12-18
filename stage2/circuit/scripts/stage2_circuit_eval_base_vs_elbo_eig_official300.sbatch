#!/bin/bash
#SBATCH --job-name=s2_circuit_eval_base_vs_elbo_eig
#SBATCH --partition=short
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage2/circuit/hpc_bundle/logs/slurm_%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage2/circuit/hpc_bundle/logs/slurm_%x_%j.err
# Official-300 Circuit Decoding evaluation: Base Llama-3.1-8B-Instruct (GPU 0) vs ELBO+EIG student (GPU 1).
# Evaluation only -- no training, adapter/manifest/prompts are read-only.  Same A100 request syntax as Job D1.
# The human submits this manually:
#   sbatch /path/to/REPO_ROOT/scripts/stage2_circuit_eval_base_vs_elbo_eig_official300.sbatch
# Resumable: re-submitting after a timeout regenerates only the rows that have no completed episode file.

set -euo pipefail
ENV=/path/to/conda/envs/mtp_circuit_train            # 1. the GPU env that trained the student
export PATH="$ENV/bin:$PATH"
PYTHON="$ENV/bin/python"
BUNDLE=/path/to/REPO_ROOT/stage2/circuit/hpc_bundle
CONFIG=$BUNDLE/evaluation/configs/official300_base_vs_elbo_eig.yaml
OUT=$BUNDLE/outputs/stage2_circuit/eval_official300_base_vs_elbo_eig_seed0
ADAPTER=$BUNDLE/outputs/stage2_circuit/elbo_eig_llama31_8b_lora_seed0/adapter_final
SCRIPT=/path/to/REPO_ROOT/scripts/stage2_circuit_eval_base_vs_elbo_eig_official300.sbatch
cd "$BUNDLE"                                                    # 2.

# 3. offline HF loading (checkpoint + tokenizer are in ~/.cache/huggingface, verified by preflight)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 MTP_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-16} / 2 ))
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8

echo "job $SLURM_JOB_ID on $(hostname) start $(date)  python=$PYTHON"
"$PYTHON" -c "import torch,transformers,peft,scipy; print('torch',torch.__version__,'cuda',torch.version.cuda,'transformers',transformers.__version__,'peft',peft.__version__,'scipy',scipy.__version__)"

# 4. frozen manifest / prompt / code hashes (fails before any GPU work on a mismatch)
sha256sum --quiet -c data/circuit_decoding/frozen/circuit_pre_job_d_v1_sha256.txt && echo "frozen v1 (manifest, prompts, parser): OK"
echo "a4852bcb6c8fc1461e86a358cea5f433d304d15a0558fd63f50ba20713f9fef8  data/circuit_decoding/official_test_manifest.json" | sha256sum --quiet -c && echo "official manifest hash: OK"

# 5. adapter
test -f "$ADAPTER/adapter_model.safetensors" && test -f "$ADAPTER/adapter_config.json" && echo "adapter: OK ($ADAPTER)"
grep -q "TRAINING COMPLETE" "$ADAPTER/../training_report.md" && echo "training report: COMPLETE"

# 6.-7. GPUs
nvidia-smi
"$PYTHON" - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA unavailable"
n = torch.cuda.device_count()
assert n == 2, f"expected exactly 2 visible GPUs, got {n}"
for i in range(n):
    p = torch.cuda.get_device_properties(i); print(f"gpu[{i}] {p.name} {p.total_memory/2**30:.0f} GiB")
PY

# immutability: a completed evaluation dir is never overwritten
if [ -f "$OUT/overall_results.json" ]; then echo "STOP: $OUT already complete"; exit 3; fi
mkdir -p "$OUT/logs"
"$PYTHON" evaluation/preflight_official300.py --config "$CONFIG" --skip-pytest --slurm-script "$SCRIPT" \
    --report "$OUT/logs/preflight_in_job_${SLURM_JOB_ID}.md" --allow-partial-output

# smoke (4 official rows per condition, both GPUs in parallel); abort before the full run on failure
CUDA_VISIBLE_DEVICES=0 "$PYTHON" evaluation/evaluate_official_circuit.py --config "$CONFIG" --condition base            --mode smoke > "$OUT/logs/smoke_base.log" 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=1 "$PYTHON" evaluation/evaluate_official_circuit.py --config "$CONFIG" --condition elbo_eig_student --mode smoke > "$OUT/logs/smoke_student.log" 2>&1 &
P1=$!
S0=0; S1=0; wait $P0 || S0=$?; wait $P1 || S1=$?
tail -n 3 "$OUT/logs/smoke_base.log" "$OUT/logs/smoke_student.log"
if [ "$S0" -ne 0 ] || [ "$S1" -ne 0 ]; then echo "SMOKE FAILED (base=$S0 student=$S1) -- aborting before the full evaluation"; exit 2; fi
echo "smoke PASS for both conditions $(date)"

# 8.-10. full run: Base on GPU 0, Student on GPU 1, wait for both
CUDA_VISIBLE_DEVICES=0 "$PYTHON" evaluation/evaluate_official_circuit.py --config "$CONFIG" --condition base            --mode full > "$OUT/logs/full_base.log" 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=1 "$PYTHON" evaluation/evaluate_official_circuit.py --config "$CONFIG" --condition elbo_eig_student --mode full > "$OUT/logs/full_student.log" 2>&1 &
P1=$!
S0=0; S1=0; wait $P0 || S0=$?; wait $P1 || S1=$?
tail -n 2 "$OUT/logs/full_base.log" "$OUT/logs/full_student.log"
if [ "$S0" -ne 0 ] || [ "$S1" -ne 0 ]; then echo "FULL RUN FAILED (base=$S0 student=$S1); re-submit to resume"; exit 1; fi

# 11. exactly 300 completed rows per condition
for c in base elbo_eig_student; do
  n=$(wc -l < "$OUT/$c/trajectories.jsonl"); echo "$c: $n rows"; [ "$n" -eq 300 ] || { echo "STOP: $c has $n rows"; exit 4; }
done

# 12.-13. paired metrics + report (CPU)
"$PYTHON" evaluation/compare_conditions.py --config "$CONFIG"
"$PYTHON" evaluation/report_evaluation.py --config "$CONFIG"
"$PYTHON" -m pip list --format=freeze 2>/dev/null > "$OUT/environment.txt" || true
echo "end $(date)"
