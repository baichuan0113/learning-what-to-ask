#!/bin/bash
#SBATCH --job-name=s2_movie_s70_sft_compile
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/logs/slurm_%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/logs/slurm_%x_%j.err
# Job M-S70 (movie plan sections 16.4, 20): CPU-only follow-up of M-T70 -- Action-only SFT compile from the 70B Master
# Traces (frozen compiler, teacher recommendation as final target, D12) -> SFT QC (+ 8B tokenizer: 0 truncation at 4096)
# -> freeze movie_70b_teacher_sft_v1 -> D5 student training preflight.  --gres=gpu:1 only because this cluster rejects
# jobs without a GPU request; CUDA_VISIBLE_DEVICES is emptied.  Submitted by teacher_70b/submit_pipeline.sh with
# --dependency=afterok:<T70>.

set -euo pipefail
ENV=/path/to/conda/envs/mtp_circuit_train
export PATH="$ENV/bin:$PATH"
PYTHON="$ENV/bin/python"
BUNDLE=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie
T70=$BUNDLE/teacher_70b
CONFIG=$T70/configs/llama31_70b_instruct_teacher.yaml
TRACES=$BUNDLE/data/movie_recommendation/master_traces_70b
TRAIN_CFG=$BUNDLE/training/configs/llama31_70b_instruct_llama31_8b_lora_seed0.yaml
D5_SCRIPT=/path/to/REPO_ROOT/scripts/stage2_movie_train_llama31_70b_instruct_llama31_8b.sbatch
cd "$BUNDLE"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 MTP_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH=$T70:$BUNDLE${PYTHONPATH:+:$PYTHONPATH}

echo "job $SLURM_JOB_ID on $(hostname) start $(date)  python=$PYTHON"

# 1. inputs: frozen v1, the three 70B trace files, a PASSing 70B Master Trace QC
sha256sum --quiet -c data/movie_recommendation/frozen/movie_pre_job_d_v1_sha256.txt && echo "frozen movie_pre_job_d_v1: OK"
for SPLIT in train val synthetic_test; do
  test -f "$TRACES/$SPLIT/llama31_70b_instruct.jsonl" || { echo "STOP: $TRACES/$SPLIT/llama31_70b_instruct.jsonl missing (M-T70 incomplete)"; exit 5; }
done
grep -q '"status": "PASS"' "$TRACES/reports/master_trace_70b_qc.json" && echo "70B Master Trace QC: PASS" || { echo "STOP: 70B Master Trace QC not PASS"; exit 5; }

# 2. Action-only SFT compile + QC (frozen validator + cross-dataset checks + 8B tokenizer truncation check) + freeze
"$PYTHON" teacher_70b/compile_70b_sft.py --config "$CONFIG"
"$PYTHON" teacher_70b/validate_70b_sft.py --config "$CONFIG" --tokenizer-check
"$PYTHON" teacher_70b/freeze_70b_sft.py --config "$CONFIG"
sha256sum --quiet -c data/movie_recommendation/frozen/movie_70b_teacher_sft_v1_sha256.txt && echo "frozen movie_70b_teacher_sft_v1: OK"

# 3. D5 student training preflight (CPU: frozen coverage, recipe identity vs the ELBO+EIG anchor, masking, 0 truncation)
"$PYTHON" training/validate_training_setup.py --config "$TRAIN_CFG" --slurm-script "$D5_SCRIPT" \
    --report "$T70/docs/stage2_movie_70b_distilled_8b_training_preflight.md"
grep -q "READY FOR SBATCH" "$T70/docs/stage2_movie_70b_distilled_8b_training_preflight.md" && echo "D5 preflight: READY"
echo "S70 COMPLETE $(date)"
