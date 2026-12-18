#!/bin/bash
#SBATCH --job-name=reb_train_movie_elbo_eig_v2_llama31_8b_lora_seed1
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=10:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage2/rebuttal/logs/slurm_%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage2/rebuttal/logs/slurm_%x_%j.err
# REBUTTAL (2026-11-10): generic movie student training = the frozen Job M-D recipe (2 x A100, torchrun DDP, assistant-only loss,
# 3 epochs, best-val checkpoint) for ANY generated config (second backbone / seed replicate); the config's `protocol` key selects
# v1 (action-only) or v2 (belief scratchpad).  Same steps as stage2_movie_train_elbo_eig_llama31_8b.sbatch.  Synthetic val only.
#   sbatch --export=ALL,CFG=training/configs/<name>.yaml,VARIANT=v1|v2 --job-name=reb_train_movie_<name> \
#          /path/to/REPO_ROOT/stage2/rebuttal/scripts/rebuttal_train_movie.sbatch
set -euo pipefail
CFG=training/configs/elbo_eig_v2_llama31_8b_lora_seed1.yaml
VARIANT=v2
ENV=/path/to/conda/envs/mtp_circuit_train
export PATH="$ENV/bin:$PATH"
PYTHON="$ENV/bin/python"
BUNDLE=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie
SCRIPT=/path/to/REPO_ROOT/scripts/reb_train_movie_elbo_eig_v2_llama31_8b_lora_seed1.sbatch
cd "$BUNDLE"
CONFIG="$BUNDLE/$CFG"
OUT="$BUNDLE/$("$PYTHON" -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['output_dir'])" "$CONFIG")"
NAME=$(basename "$CFG" .yaml)
export MTP_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-16} / 2 ))
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN
unset MTP_BASE_MODEL
echo "job $SLURM_JOB_ID on $(hostname) start $(date)  config=$CFG variant=$VARIANT out=$OUT"
"$PYTHON" -c "import torch,transformers,peft; print('torch',torch.__version__,'cuda',torch.version.cuda,'transformers',transformers.__version__,'peft',peft.__version__)"

# 1. frozen hashes
sha256sum --quiet -c data/movie_recommendation/frozen/movie_pre_job_d_v1_sha256.txt && echo "frozen movie_pre_job_d_v1: OK"
if [ "$VARIANT" = "v2" ]; then sha256sum --quiet -c data/movie_recommendation/frozen/movie_v2_sft_sha256.txt && echo "frozen movie_v2_sft: OK"; fi
if grep -q "TRAINING COMPLETE" "$OUT/training_report.md" 2>/dev/null; then echo "already trained -> nothing to do"; exit 0; fi

# 2. GPUs
nvidia-smi -L
"$PYTHON" - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA unavailable"
n = torch.cuda.device_count(); assert n == 2, f"expected exactly 2 visible GPUs, got {n}"
assert torch.cuda.is_bf16_supported(), "bf16 unsupported"
for i in range(n):
    p = torch.cuda.get_device_properties(i); print(f"gpu[{i}] {p.name} {p.total_memory/2**30:.0f} GiB")
PY

# 3. in-job preflight (CPU)
"$PYTHON" training/validate_training_setup.py --config "$CONFIG" --slurm-script "$SCRIPT" \
    --report "/path/to/REPO_ROOT/stage2/rebuttal/logs/preflight_movie_${NAME}_${SLURM_JOB_ID}.md"

# 4. train (2-process DDP)
torchrun --standalone --nproc_per_node=2 training/train_sft.py --config "$CONFIG"

# 5. post-training checks (synthetic val smoke, GPU 0) + report + adapter hash file
CUDA_VISIBLE_DEVICES=0 "$PYTHON" training/post_train_checks.py --config "$CONFIG"
"$PYTHON" training/write_training_report.py --config "$CONFIG"
sha256sum "$OUT/adapter_final/adapter_model.safetensors" "$OUT/adapter_final/adapter_config.json" > "$OUT/adapter_final_sha256.txt"
grep -q "TRAINING COMPLETE" "$OUT/training_report.md" && echo "TRAINING COMPLETE $NAME $(date)"
grep -E 'format smoke-test|best eval loss|wall-clock' "$OUT/training_report.md"

# 6. home quota: move the HF Trainer checkpoints (optimizer states; adapter_final is already saved) to the scratch offload dir,
#    the handling the user approved on 2026-11-10 for all finished runs
OFFLOAD=/lustre/smuexa01/client/path/to/OFFLOAD_DIR/checkpoints_20261110/${OUT#/path/to/REPO_ROOT/}
if [ -d "$OUT/checkpoints" ] && [ -d "$OUT/adapter_final" ]; then mkdir -p "$OFFLOAD" && mv "$OUT/checkpoints" "$OFFLOAD/" && echo "checkpoints moved to $OFFLOAD/checkpoints ($(du -sh "$OFFLOAD/checkpoints" | cut -f1))"; fi
