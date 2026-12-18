#!/bin/bash
#SBATCH --job-name=s2_movie_d_particle_bayes_eig_v2
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/logs/slurm_%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/logs/slurm_%x_%j.err
# Job M-D2: LoRA SFT on the frozen v2 (belief-scratchpad) particle_bayes_eig movie SFT dataset
# (v2 plan D6; recipe identical to v1 except protocol v2 / max_seq_length 6144 / smoke budgets 96 + 640).  2 x A100, torchrun DDP,
# assistant-only loss, seed 0, 3 epochs, ~3.6k x 4.5k-token dialogues -> expected 3.5-4.5 h.  Synthetic val only.
# Mirrors stage2/circuit/scripts/stage2_circuit_train_elbo_eig_llama31_8b.sbatch.  Submit (after a READY preflight):
#   sbatch /path/to/REPO_ROOT/scripts/stage2_movie_train_particle_bayes_eig_v2_llama31_8b.sbatch
# (`batch` partition, 8 h; --gres=gpu:2 + this account verified by the circuit jobs.)

set -euo pipefail
ENV=/path/to/conda/envs/mtp_circuit_train
export PATH="$ENV/bin:$PATH"
PYTHON="$ENV/bin/python"
BUNDLE=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie
CONFIG=$BUNDLE/training/configs/particle_bayes_eig_v2_llama31_8b_lora_seed0.yaml
SCRIPT=/path/to/REPO_ROOT/scripts/stage2_movie_train_particle_bayes_eig_v2_llama31_8b.sbatch
OUT=$BUNDLE/outputs/stage2_movie/particle_bayes_eig_v2_llama31_8b_lora_seed0
cd "$BUNDLE"

# offline: the checkpoint/tokenizer are cached in ~/.cache/huggingface (verified by preflight)
export MTP_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-16} / 2 ))
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8     # controlled reproducibility; bit-identical DDP not claimed
export NCCL_DEBUG=WARN

echo "job $SLURM_JOB_ID on $(hostname) start $(date)  python=$PYTHON"
"$PYTHON" -c "import torch,transformers,peft; print('torch',torch.__version__,'cuda',torch.version.cuda,'transformers',transformers.__version__,'peft',peft.__version__)"

# 1. frozen hashes (fail before training on any mismatch)
sha256sum --quiet -c data/movie_recommendation/frozen/movie_pre_job_d_v1_sha256.txt && echo "frozen movie_pre_job_d_v1: OK"
sha256sum --quiet -c data/movie_recommendation/frozen/movie_v2_sft_sha256.txt && echo "frozen movie_v2_sft: OK"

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

# 3. CPU-side preflight inside the job (frozen coverage, recipe identity vs the ELBO+EIG anchor, model, masking,
#    0 truncation at 6144, output dir unique)
"$PYTHON" training/validate_training_setup.py --config "$CONFIG" --slurm-script "$SCRIPT" \
    --report "$BUNDLE/logs/job_d_particle_bayes_eig_v2_preflight_in_job_${SLURM_JOB_ID}.md"

# 4. train (2-process DDP)
torchrun --standalone --nproc_per_node=2 training/train_sft.py --config "$CONFIG"

# 5. post-training checks on synthetic val (single process, GPU 0) + report + frozen adapter hashes
CUDA_VISIBLE_DEVICES=0 "$PYTHON" training/post_train_checks.py --config "$CONFIG"
"$PYTHON" training/write_training_report.py --config "$CONFIG"
sha256sum "$OUT/adapter_final/adapter_model.safetensors" "$OUT/adapter_final/adapter_config.json" > "$OUT/adapter_final_sha256.txt"
grep -q "TRAINING COMPLETE" "$OUT/training_report.md" && echo "adapter frozen: $(head -1 "$OUT/adapter_final_sha256.txt")"
echo "end $(date)"
