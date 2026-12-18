#!/bin/bash
#SBATCH --job-name=s2_movie_t70_teacher_data
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=04:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/logs/slurm_%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/logs/slurm_%x_%j.err
# Job M-T70 (movie plan sections 16, 20): meta-llama/Llama-3.1-70B-Instruct (BF16, TP=4, vLLM 0.11, exact legal-string
# trie constraint) rolled out on the frozen episode_bank_main train / val / synthetic_test rows with the D1 environment
# -> 70B Master Traces (+ post-hoc particle-EIG diagnostics) -> QC -> teacher report.  The SFT compile / QC / freeze and
# the D5 student preflight run in the separate CPU job M-S70 (stage2_movie_70b_sft_compile.sbatch, afterok).
# Resumable: re-submit the same script after a timeout; completed waves (part files) are never regenerated and the smoke
# benchmark is skipped once it has passed.  `batch` partition (the short QOS refuses 4-GPU jobs).  Mirrors
# stage2/circuit/scripts/stage2_circuit_70b_teacher_data.sbatch.  Submit only after teacher_70b/preflight_t70.py prints
# READY FOR SBATCH:
#   bash teacher_70b/submit_pipeline.sh          (T70 -> S70 with afterok; records job ids in run_manifest.json)

set -euo pipefail
ENV=/path/to/conda/envs/mtp_circuit_train          # vLLM 0.11.0 + torch 2.8.0+cu128 (read-only reuse; nothing installed)
export PATH="$ENV/bin:$PATH"
PYTHON="$ENV/bin/python"
BUNDLE=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie
T70=$BUNDLE/teacher_70b
CONFIG=$T70/configs/llama31_70b_instruct_teacher.yaml
TRACES=$BUNDLE/data/movie_recommendation/master_traces_70b
cd "$BUNDLE"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 MTP_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0 OMP_NUM_THREADS=8
export VLLM_LOGGING_LEVEL=INFO VLLM_CONFIGURE_LOGGING=1
export PYTHONPATH=$T70:$BUNDLE${PYTHONPATH:+:$PYTHONPATH}     # vLLM workers import legal_logits_processor by FQCN
export NCCL_DEBUG=WARN

echo "job $SLURM_JOB_ID on $(hostname) start $(date)  python=$PYTHON"
"$PYTHON" -c "import torch,transformers,vllm; print('torch',torch.__version__,'cuda',torch.version.cuda,'transformers',transformers.__version__,'vllm',vllm.__version__)"

# 1. frozen inputs (bank, prompts, reused code) + pre-Job-D readiness + teacher checkpoint present
sha256sum --quiet -c data/movie_recommendation/frozen/movie_pre_job_d_v1_sha256.txt && echo "frozen movie_pre_job_d_v1 (bank, prompts, parser code): OK"
grep -q 'Overall status: \*\*READY\*\*' docs/stage2_movie_pre_job_d_report.md && echo "pre-Job-D readiness report: READY"
"$PYTHON" - <<'PY'
import sys
sys.path.insert(0, "teacher_70b")
from common import DEFAULT_CONFIG, hf_snapshot_dir, hf_snapshot_shards, load_config
cfg = load_config(DEFAULT_CONFIG)
snap = hf_snapshot_dir(cfg["teacher_model"], cfg["teacher_revision"])
assert snap, f"STOP: {cfg['teacher_model']}@{cfg['teacher_revision']} not cached"
sh = hf_snapshot_shards(snap)
assert sh["n_shards"] > 0 and not sh["missing"], f"STOP: missing shards {sh['missing']}"
print(f"teacher checkpoint: {snap} ({sh['n_shards']} shards, {sh['bytes']/2**30:.0f} GiB, on_scratch={sh['on_scratch']})")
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

# 3. unit tests (CPU, mock teacher) before any 70B generation
"$PYTHON" -m pytest teacher_70b/tests -q -p no:cacheprovider 2>&1 | tail -3

# 4. smoke: 20 debug-bank episodes + hard QC + throughput benchmark on 192 main-train rows -- abort before the full run on failure
if [ -f "$TRACES/smoke/smoke_report.json" ] && grep -q '"status": "PASS"' "$TRACES/smoke/smoke_report.json"; then
  echo "smoke already PASS (resume) -- skipping"
else
  "$PYTHON" teacher_70b/generate_70b_master_traces.py --config "$CONFIG" --mode smoke
fi

# 5. full rollout: train, val, synthetic_test (resumable, atomic waves; diagnostics added at merge)
for SPLIT in train val synthetic_test; do
  "$PYTHON" teacher_70b/generate_70b_master_traces.py --config "$CONFIG" --mode full --split "$SPLIT" --resume
done
for SPLIT in train val synthetic_test; do
  test -f "$TRACES/$SPLIT/llama31_70b_instruct.jsonl" || { echo "STOP: $SPLIT traces incomplete -- re-submit to resume"; exit 5; }
done

# 6. Master Trace QC (hard: valid-question rate 1.000, pairing with the Bayesian traces, leakage, diagnostics) + teacher report
"$PYTHON" teacher_70b/validate_70b_master_traces.py --config "$CONFIG"
"$PYTHON" teacher_70b/report_70b_teacher.py --config "$CONFIG" > "$BUNDLE/logs/report_70b_teacher_${SLURM_JOB_ID}.log"
tail -n 30 "$BUNDLE/logs/report_70b_teacher_${SLURM_JOB_ID}.log"
"$PYTHON" -m pip list --format=freeze 2>/dev/null > "$T70/docs/environment_t70.txt" || true
echo "T70 COMPLETE $(date)"
