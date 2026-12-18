#!/bin/bash
#SBATCH --job-name=s2_circuit_t70_teacher_data
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=04:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage2/circuit/hpc_bundle/teacher_70b/logs/slurm_%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage2/circuit/hpc_bundle/teacher_70b/logs/slurm_%x_%j.err
# Job T70 (70B plan sections 33-35): meta-llama/Llama-3.1-70B-Instruct (BF16, TP=4, vLLM) rolled out on the frozen
# episode_bank_main train+val rows -> 70B Master Traces -> QC -> teacher report -> Action-only SFT -> SFT QC -> freeze.
# Resumable: re-submit the same script after a timeout; completed waves (part files) are never regenerated and the
# smoke benchmark is skipped once it has passed.  `batch` partition: the short QOS refuses 4-GPU jobs (QOSMaxGRESPerUser);
# 4 h requested (full run ~25 min); if it times out, re-submit (`bash teacher_70b/submit_pipeline.sh --resume-t70`) -- plan sec 35.
#   sbatch teacher_70b/scripts/stage2_circuit_70b_teacher_data.sbatch          (submitted by teacher_70b/submit_pipeline.sh)

set -euo pipefail
ENV=/path/to/conda/envs/mtp_circuit_train          # vLLM 0.11.0 + torch 2.8.0+cu128 (read-only reuse; nothing installed)
export PATH="$ENV/bin:$PATH"
PYTHON="$ENV/bin/python"
BUNDLE=/path/to/REPO_ROOT/stage2/circuit/hpc_bundle
T70=$BUNDLE/teacher_70b
CONFIG=$T70/configs/llama31_70b_instruct_teacher.yaml
TRAIN_CFG=$BUNDLE/training/configs/llama3_70b_teacher_to_llama31_8b_seed0.yaml
S70_SCRIPT=$T70/scripts/stage2_circuit_train_70b_distilled_8b.sbatch
TRACES=$BUNDLE/data/circuit_decoding/master_traces_70b
cd "$BUNDLE"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 MTP_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0 OMP_NUM_THREADS=8
export VLLM_LOGGING_LEVEL=INFO VLLM_CONFIGURE_LOGGING=1
export PYTHONPATH=$T70:$BUNDLE:$BUNDLE/evaluation${PYTHONPATH:+:$PYTHONPATH}   # vLLM workers import legal_logits_processor
export NCCL_DEBUG=WARN

echo "job $SLURM_JOB_ID on $(hostname) start $(date)  python=$PYTHON"
"$PYTHON" -c "import torch,transformers,vllm,xgrammar; print('torch',torch.__version__,'cuda',torch.version.cuda,'transformers',transformers.__version__,'vllm',vllm.__version__)"

# 1. frozen inputs (bank, prompts, parser code) + teacher checkpoint present
sha256sum --quiet -c data/circuit_decoding/frozen/circuit_pre_job_d_v1_sha256.txt && echo "frozen v1 (bank, prompts, parser code): OK"
"$PYTHON" - <<'PY'
import json, os, sys
sys.path.insert(0, "teacher_70b")
from common import DEFAULT_CONFIG, hf_snapshot_dir, load_config
cfg = load_config(DEFAULT_CONFIG)
snap = hf_snapshot_dir(cfg["teacher_model"], cfg["teacher_revision"])
assert snap, f"STOP: {cfg['teacher_model']}@{cfg['teacher_revision']} not cached"
idx = json.load(open(os.path.join(snap, "model.safetensors.index.json")))
shards = sorted(set(idx["weight_map"].values()))
missing = [s for s in shards if not os.path.exists(os.path.join(snap, s))]
assert not missing, f"STOP: missing shards {missing}"
print(f"teacher checkpoint: {snap} ({len(shards)} shards, {sum(os.path.getsize(os.path.join(snap, s)) for s in shards)/2**30:.0f} GiB)")
PY

# 2. GPUs
nvidia-smi
"$PYTHON" - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA unavailable"
n = torch.cuda.device_count()
assert n == 4, f"expected exactly 4 visible GPUs, got {n}"
for i in range(n):
    p = torch.cuda.get_device_properties(i); print(f"gpu[{i}] {p.name} {p.total_memory/2**30:.0f} GiB")
PY

# 3. static / unit tests (CPU, mock teacher) before any 70B generation
"$PYTHON" -m pytest teacher_70b/tests -q -p no:cacheprovider 2>&1 | tail -3

# 4. smoke benchmark (24 train episodes, concurrency settings) -- abort before the full rollout on failure
if [ -f "$TRACES/smoke/smoke_report.json" ] && grep -q '"status": "PASS"' "$TRACES/smoke/smoke_report.json"; then
  echo "smoke already PASS (resume) -- skipping"
else
  "$PYTHON" teacher_70b/generate_70b_master_traces.py --config "$CONFIG" --mode smoke
fi

# 5. full rollout: train then val (resumable, atomic waves)
"$PYTHON" teacher_70b/generate_70b_master_traces.py --config "$CONFIG" --mode full --split train --resume
"$PYTHON" teacher_70b/generate_70b_master_traces.py --config "$CONFIG" --mode full --split val --resume
test -f "$TRACES/train/llama31_70b_instruct.jsonl" && test -f "$TRACES/val/llama31_70b_instruct.jsonl" || { echo "STOP: traces incomplete -- re-submit to resume"; exit 5; }

# 6. Master Trace QC (hard) + teacher metrics report
"$PYTHON" teacher_70b/validate_70b_master_traces.py --config "$CONFIG"
"$PYTHON" teacher_70b/report_70b_teacher.py --config "$CONFIG" > "$T70/logs/report_70b_teacher_${SLURM_JOB_ID}.log"
tail -n 25 "$T70/logs/report_70b_teacher_${SLURM_JOB_ID}.log"

# 7. Action-only SFT compile + QC (incl. 8B tokenizer truncation/masking check) + freeze
"$PYTHON" teacher_70b/compile_70b_sft.py --config "$CONFIG"
"$PYTHON" teacher_70b/validate_70b_sft.py --config "$CONFIG" --tokenizer-check
"$PYTHON" teacher_70b/freeze_70b_sft.py --config "$CONFIG"
sha256sum --quiet -c data/circuit_decoding/frozen/circuit_70b_teacher_sft_v1_sha256.txt && echo "frozen circuit_70b_teacher_sft_v1: OK"

# 8. S70 training preflight (CPU-side: counts, hashes, truncation, masking, LoRA modules, unique output dir)
"$PYTHON" training/validate_training_setup.py --config "$TRAIN_CFG" --slurm-script "$S70_SCRIPT" \
    --report "$T70/docs/stage2_circuit_70b_distilled_8b_training_preflight.md"
grep -q "READY FOR MANUAL SBATCH" "$T70/docs/stage2_circuit_70b_distilled_8b_training_preflight.md" && echo "S70 preflight: READY"
"$PYTHON" -m pip list --format=freeze 2>/dev/null > "$T70/docs/environment_t70.txt" || true
echo "T70 COMPLETE $(date)"
