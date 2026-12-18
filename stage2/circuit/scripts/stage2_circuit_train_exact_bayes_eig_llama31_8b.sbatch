#!/bin/bash
#SBATCH --job-name=s2_circuit_d3_exact_bayes_eig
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
# Job D3_EXACT_BAYES_EIG: LoRA SFT of meta-llama/Llama-3.1-8B-Instruct on the frozen Exact-Bayes+EIG circuit_sft_v1 dataset (identical D1 recipe, plan sec 33).
# 2 x A100 on one node, torchrun DDP, assistant-only loss, seed 0, 3 epochs.  Synthetic val only.
# The human submits this manually:
#   sbatch /path/to/REPO_ROOT/scripts/stage2_circuit_train_exact_bayes_eig_llama31_8b.sbatch
# (`short` partition: verified 4 h max; --gres=gpu:2 + this account verified by earlier jobs.)

set -euo pipefail
ENV=/path/to/conda/envs/mtp_circuit_train
export PATH="$ENV/bin:$PATH"
PYTHON="$ENV/bin/python"
BUNDLE=/path/to/REPO_ROOT/stage2/circuit/hpc_bundle
CONFIG=$BUNDLE/training/configs/exact_bayes_eig_llama31_8b_lora_seed0.yaml
SCRIPT=/path/to/REPO_ROOT/scripts/stage2_circuit_train_exact_bayes_eig_llama31_8b.sbatch
cd "$BUNDLE"

# offline: the checkpoint/tokenizer are cached in ~/.cache/huggingface (verified by preflight)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-16} / 2 ))
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8     # controlled reproducibility; bit-identical DDP not claimed
export NCCL_DEBUG=WARN

echo "job $SLURM_JOB_ID on $(hostname) start $(date)  python=$PYTHON"
"$PYTHON" -c "import torch,transformers,peft; print('torch',torch.__version__,'cuda',torch.version.cuda,'transformers',transformers.__version__,'peft',peft.__version__)"

# 1. frozen hashes (fail before training on any mismatch)
sha256sum --quiet -c data/circuit_decoding/frozen/circuit_pre_job_d_v1_sha256.txt && echo "frozen v1: OK"

# 2. GPUs
nvidia-smi
"$PYTHON" - <<'PY'
import torch, sys
n = torch.cuda.device_count()
assert torch.cuda.is_available(), "CUDA unavailable"
assert n == 2, f"expected exactly 2 visible GPUs, got {n}"
assert torch.cuda.is_bf16_supported(), "bf16 unsupported"
for i in range(n):
    p = torch.cuda.get_device_properties(i); print(f"gpu[{i}] {p.name} {p.total_memory/2**30:.0f} GiB")
PY

# 3. CPU-side preflight inside the job (teacher path, model, masking, truncation, output dir unique)
"$PYTHON" training/validate_training_setup.py --config "$CONFIG" --slurm-script "$SCRIPT" \
    --report "$BUNDLE/logs/job_d3_exact_bayes_eig_preflight_in_job_${SLURM_JOB_ID}.md"

# 4. train (2-process DDP)
torchrun --standalone --nproc_per_node=2 training/train_sft.py --config "$CONFIG"

# 5. post-training checks on synthetic val (single process, GPU 0) + report
CUDA_VISIBLE_DEVICES=0 "$PYTHON" training/post_train_checks.py --config "$CONFIG"
"$PYTHON" training/write_training_report.py --config "$CONFIG"
echo "end $(date)"
