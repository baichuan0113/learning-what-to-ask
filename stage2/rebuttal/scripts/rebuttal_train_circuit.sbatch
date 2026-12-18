#!/bin/bash
#SBATCH --job-name=reb_train_circuit
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage2/rebuttal/logs/slurm_%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage2/rebuttal/logs/slurm_%x_%j.err
# REBUTTAL (2026-11-10): generic circuit student training = the frozen D1 / v2 recipe (2 x A100, torchrun DDP, assistant-only loss,
# 3 epochs, best-val checkpoint) for ANY generated config (second backbone / seed replicate).  Same steps as
# stage2_circuit_train_elbo_eig_llama31_8b.sbatch (v1) and stage2_circuit_v2_train_elbo_eig.sbatch (v2).  Synthetic val only.
#   sbatch --export=ALL,CFG=training/configs/<name>.yaml,VARIANT=v1|v2 --job-name=reb_train_circuit_<name> \
#          /path/to/REPO_ROOT/stage2/rebuttal/scripts/rebuttal_train_circuit.sbatch
set -euo pipefail
: "${CFG:?CFG=<training config, relative to the bundle>}"
: "${VARIANT:?VARIANT=v1|v2}"
ENV=/path/to/conda/envs/mtp_circuit_train
export PATH="$ENV/bin:$PATH"
PYTHON="$ENV/bin/python"
BUNDLE=/path/to/REPO_ROOT/stage2/circuit/hpc_bundle
SCRIPT=/path/to/REPO_ROOT/stage2/rebuttal/scripts/rebuttal_train_circuit.sbatch
cd "$BUNDLE"
CONFIG="$BUNDLE/$CFG"
OUT="$BUNDLE/$("$PYTHON" -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['output_dir'])" "$CONFIG")"
NAME=$(basename "$CFG" .yaml)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 MTP_OFFLINE=1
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
sha256sum --quiet -c data/circuit_decoding/frozen/circuit_pre_job_d_v1_sha256.txt && echo "frozen v1: OK"
if [ "$VARIANT" = "v2" ]; then "$PYTHON" freeze_v2.py --verify --sft-dir data/circuit_decoding/sft/circuit_sft_v2; fi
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

# 3. in-job preflight (CPU; model cached, masking, truncation, template self-check, output dir unique)
# the *_mb.py entry points = the frozen trainer / preflight / post-checks with training/backbone_patches.py applied first
# (family-aware masking + the config's chat template / pad token); the pinned train_sft.py / assistant_masking.py stay untouched.
"$PYTHON" training/validate_training_setup_mb.py --variant "$VARIANT" --config "$CONFIG" --slurm-script "$SCRIPT" \
    --report "/path/to/REPO_ROOT/stage2/rebuttal/logs/preflight_${NAME}_${SLURM_JOB_ID}.md"

# 4. train (2-process DDP)
torchrun --standalone --nproc_per_node=2 training/train_sft_mb.py --variant "$VARIANT" --config "$CONFIG"

# 5. post-training checks (synthetic val smoke, GPU 0) + report + adapter hash file
CUDA_VISIBLE_DEVICES=0 "$PYTHON" training/post_train_checks_mb.py --variant "$VARIANT" --config "$CONFIG"
"$PYTHON" training/write_training_report.py --config "$CONFIG"
sha256sum "$OUT/adapter_final/adapter_model.safetensors" "$OUT/adapter_final/adapter_config.json" > "$OUT/adapter_final_sha256.txt"
grep -q "TRAINING COMPLETE" "$OUT/training_report.md" && echo "TRAINING COMPLETE $NAME $(date)"
grep -E 'format smoke-test|best eval loss|wall-clock' "$OUT/training_report.md"

# 6. home quota: move the HF Trainer checkpoints (optimizer states; adapter_final is already saved) to the scratch offload dir,
#    the handling the user approved on 2026-11-10 for all finished runs
OFFLOAD=/lustre/smuexa01/client/path/to/OFFLOAD_DIR/checkpoints_20261110/${OUT#/path/to/REPO_ROOT/}
if [ -d "$OUT/checkpoints" ] && [ -d "$OUT/adapter_final" ]; then mkdir -p "$OFFLOAD" && mv "$OUT/checkpoints" "$OFFLOAD/" && echo "checkpoints moved to $OFFLOAD/checkpoints ($(du -sh "$OFFLOAD/checkpoints" | cut -f1))"; fi
