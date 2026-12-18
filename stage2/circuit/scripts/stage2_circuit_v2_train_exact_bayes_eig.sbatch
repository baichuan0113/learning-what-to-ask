#!/bin/bash
#SBATCH --job-name=s2_circuit_v2_train_exact_bayes_eig
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage2/circuit/hpc_bundle/logs/slurm_%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage2/circuit/hpc_bundle/logs/slurm_%x_%j.err
# v2 belief-scratchpad student: LoRA SFT of Llama-3.1-8B-Instruct on the frozen exact_bayes_eig circuit_sft_v2 dataset with the
# identical D1 recipe (2 x A100, torchrun DDP, assistant-only loss, seed 0, 3 epochs; max_seq_length 4096).  Synthetic val only.
#   sbatch /path/to/REPO_ROOT/scripts/stage2_circuit_v2_train_exact_bayes_eig.sbatch
set -euo pipefail
ENV=/path/to/conda/envs/mtp_circuit_train
export PATH="$ENV/bin:$PATH"
PYTHON="$ENV/bin/python"
BUNDLE=/path/to/REPO_ROOT/stage2/circuit/hpc_bundle
CONFIG=$BUNDLE/training/configs/exact_bayes_eig_v2_llama31_8b_lora_seed0.yaml
SCRIPT=/path/to/REPO_ROOT/stage2/circuit/scripts/stage2_circuit_v2_train_exact_bayes_eig.sbatch
OUT=$BUNDLE/outputs/stage2_circuit/exact_bayes_eig_v2_llama31_8b_lora_seed0
cd "$BUNDLE"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 MTP_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-16} / 2 ))
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export NCCL_DEBUG=WARN
echo "job $SLURM_JOB_ID on $(hostname) start $(date)  python=$PYTHON"
"$PYTHON" -c "import torch,transformers,peft; print('torch',torch.__version__,'cuda',torch.version.cuda,'transformers',transformers.__version__,'peft',peft.__version__)"

# 1. frozen hashes (v2 list pins the v2 SFT files, prompts_v2, the v2 code and the v1 manifest)
"$PYTHON" freeze_v2.py --verify --sft-dir data/circuit_decoding/sft/circuit_sft_v2
sha256sum --quiet -c data/circuit_decoding/frozen/circuit_pre_job_d_v1_sha256.txt && echo "frozen v1: OK"
if grep -q "TRAINING COMPLETE" "$OUT/training_report.md" 2>/dev/null; then echo "already trained -> nothing to do"; exit 0; fi

# 2. GPUs
nvidia-smi
"$PYTHON" - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA unavailable"
n = torch.cuda.device_count(); assert n == 2, f"expected exactly 2 visible GPUs, got {n}"
assert torch.cuda.is_bf16_supported(), "bf16 unsupported"
for i in range(n):
    p = torch.cuda.get_device_properties(i); print(f"gpu[{i}] {p.name} {p.total_memory/2**30:.0f} GiB")
PY

# 3. in-job preflight (v2 loader/masking patches applied)
"$PYTHON" training/validate_training_setup_v2.py --config "$CONFIG" --slurm-script "$SCRIPT" \
    --report "$BUNDLE/logs/v2_train_exact_bayes_eig_preflight_in_job_${SLURM_JOB_ID}.md"

# 4. train (2-process DDP) via the v2 wrapper of the frozen trainer
torchrun --standalone --nproc_per_node=2 training/train_sft_v2.py --config "$CONFIG"

# 5. post-training checks (v2 smoke: belief + action) + report + adapter hash file
CUDA_VISIBLE_DEVICES=0 "$PYTHON" training/post_train_checks_v2.py --config "$CONFIG"
"$PYTHON" training/write_training_report.py --config "$CONFIG"
sha256sum "$OUT/adapter_final/adapter_model.safetensors" "$OUT/adapter_final/adapter_config.json" > "$OUT/adapter_final_sha256.txt"
grep -q "TRAINING COMPLETE" "$OUT/training_report.md" && echo "TRAINING COMPLETE exact_bayes_eig v2 $(date)"
