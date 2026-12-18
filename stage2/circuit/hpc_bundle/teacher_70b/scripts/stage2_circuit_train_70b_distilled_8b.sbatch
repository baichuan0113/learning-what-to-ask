#!/bin/bash
#SBATCH --job-name=s2_circuit_s70_70b_distill_8b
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
# Job S70 (70B plan sections 22-27, 33): LoRA SFT of meta-llama/Llama-3.1-8B-Instruct on the frozen 70B-teacher
# circuit_sft_70b_v1 dataset with the EXACT Job D1 recipe (2 x A100, torchrun DDP, assistant-only loss, seed 0,
# 3 epochs; D1 took 38 min).  Same launcher/env/scripts as D1; only the config differs.
#   sbatch --dependency=afterok:<T70> teacher_70b/scripts/stage2_circuit_train_70b_distilled_8b.sbatch

set -euo pipefail
ENV=/path/to/conda/envs/mtp_circuit_train
export PATH="$ENV/bin:$PATH"
PYTHON="$ENV/bin/python"
BUNDLE=/path/to/REPO_ROOT/stage2/circuit/hpc_bundle
T70=$BUNDLE/teacher_70b
CONFIG=$BUNDLE/training/configs/llama3_70b_teacher_to_llama31_8b_seed0.yaml
SCRIPT=$T70/scripts/stage2_circuit_train_70b_distilled_8b.sbatch
cd "$BUNDLE"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-16} / 2 ))
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8     # controlled reproducibility; bit-identical DDP not claimed
export NCCL_DEBUG=WARN

echo "job $SLURM_JOB_ID on $(hostname) start $(date)  python=$PYTHON"
"$PYTHON" -c "import torch,transformers,peft; print('torch',torch.__version__,'cuda',torch.version.cuda,'transformers',transformers.__version__,'peft',peft.__version__)"

# 1. frozen hashes: the D1 frozen set (bank/prompts/parser) AND the frozen 70B SFT (plan section 38)
sha256sum --quiet -c data/circuit_decoding/frozen/circuit_pre_job_d_v1_sha256.txt && echo "frozen v1: OK"
sha256sum --quiet -c data/circuit_decoding/frozen/circuit_70b_teacher_sft_v1_sha256.txt && echo "frozen circuit_70b_teacher_sft_v1: OK"
grep -q '"status": "PASS"' data/circuit_decoding/sft/circuit_sft_70b_v1/llama31_70b_instruct/sft_qc.json && echo "70B SFT QC: PASS"
grep -q '"status": "PASS"' data/circuit_decoding/master_traces_70b/reports/master_trace_70b_qc.json && echo "70B Master Trace QC: PASS"

# 2. recipe identity vs the frozen D1 config (only the 7 teacher-specific keys may differ)
"$PYTHON" - <<'PY'
import yaml
d1 = yaml.safe_load(open("training/configs/elbo_eig_llama31_8b_lora_seed0.yaml"))
s70 = yaml.safe_load(open("training/configs/llama3_70b_teacher_to_llama31_8b_seed0.yaml"))
allowed = {"experiment_name", "teacher", "train_file", "val_file", "frozen_manifest", "frozen_sha256", "output_dir"}
diff = {k for k in set(d1) | set(s70) if d1.get(k) != s70.get(k)}
assert diff <= allowed, f"STOP: S70 recipe differs from D1 in {sorted(diff - allowed)}"
assert s70["model_name_or_path"] == d1["model_name_or_path"] == "meta-llama/Llama-3.1-8B-Instruct"
print("recipe identical to D1 except", sorted(diff))
PY

# 3. GPUs
nvidia-smi
"$PYTHON" - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA unavailable"
n = torch.cuda.device_count()
assert n == 2, f"expected exactly 2 visible GPUs, got {n}"
assert torch.cuda.is_bf16_supported(), "bf16 unsupported"
for i in range(n):
    p = torch.cuda.get_device_properties(i); print(f"gpu[{i}] {p.name} {p.total_memory/2**30:.0f} GiB")
PY

# 4. CPU-side preflight inside the job (teacher path, model, masking, truncation, output dir unique)
"$PYTHON" training/validate_training_setup.py --config "$CONFIG" --slurm-script "$SCRIPT" \
    --report "$T70/logs/job_s70_preflight_in_job_${SLURM_JOB_ID}.md"

# 5. train (2-process DDP) -- identical launcher to D1
torchrun --standalone --nproc_per_node=2 training/train_sft.py --config "$CONFIG"

# 6. freeze adapter: reload base + adapter, forward pass, synthetic-val format smoke, training report
CUDA_VISIBLE_DEVICES=0 "$PYTHON" training/post_train_checks.py --config "$CONFIG"
"$PYTHON" training/write_training_report.py --config "$CONFIG"
OUT=$BUNDLE/outputs/stage2_circuit/llama31_70b_instruct_teacher_llama31_8b_lora_seed0
sha256sum "$OUT/adapter_final/adapter_model.safetensors" "$OUT/adapter_final/adapter_config.json" > "$OUT/adapter_final_sha256.txt"
grep -q "TRAINING COMPLETE" "$OUT/training_report.md" && echo "S70 adapter frozen: $(cat "$OUT/adapter_final_sha256.txt" | head -1)"
echo "S70 COMPLETE $(date)"
