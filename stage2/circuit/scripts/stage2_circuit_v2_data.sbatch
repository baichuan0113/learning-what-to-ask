#!/bin/bash
#SBATCH --job-name=s2_circuit_v2_data
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage2/circuit/hpc_bundle/logs/slurm_%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage2/circuit/hpc_bundle/logs/slurm_%x_%j.err
# v2 belief-scratchpad data job (2026-09-19): replay the three teachers' beliefs along the FROZEN v1 master traces
# (belief_replay.py, verified turn by turn), compile circuit_sft_v2 (belief + action targets), validate, freeze
# (frozen/circuit_sft_v2_*), then run the training preflights of the three v2 configs.  CPU only (the GPU is a scheduler
# requirement and is never used).  Idempotent: a verified v2 freeze skips the compile.
#   sbatch /path/to/REPO_ROOT/scripts/stage2_circuit_v2_data.sbatch
set -euo pipefail
ENV=/path/to/conda/envs/mtp_circuit
PY="$ENV/bin/python"
BUNDLE=/path/to/REPO_ROOT/stage2/circuit/hpc_bundle
SCRIPTS=/path/to/REPO_ROOT/stage2/circuit/scripts
cd "$BUNDLE"
export CUDA_VISIBLE_DEVICES=""
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 MTP_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0
export OMP_NUM_THREADS=1
W=$(( ${SLURM_CPUS_PER_TASK:-16} - 2 ))
echo "job $SLURM_JOB_ID on $(hostname) start $(date) python=$PY workers=$W"

echo "== 1. frozen v1 + unit tests"
sha256sum --quiet -c data/circuit_decoding/frozen/circuit_pre_job_d_v1_sha256.txt && echo "frozen v1: OK"
"$PY" -m pytest tests/test_v2_belief_format.py -q -p no:cacheprovider

echo "== 2. compile / validate / freeze circuit_sft_v2 (idempotent)"
if [ -f data/circuit_decoding/frozen/circuit_sft_v2_sha256.txt ] && "$PY" freeze_v2.py --verify --sft-dir data/circuit_decoding/sft/circuit_sft_v2; then
  echo "frozen v2 exists and verifies -> compile skipped"
else
  if [ -f data/circuit_decoding/frozen/circuit_sft_v2_sha256.txt ]; then echo "STOP: frozen v2 exists but does not verify"; exit 3; fi
  "$PY" compile_sft_dataset_v2.py --traces-dir data/circuit_decoding/master_traces --out-dir data/circuit_decoding/sft/circuit_sft_v2 --workers "$W"
  "$PY" validate_sft_dataset_v2.py --sft-dir data/circuit_decoding/sft/circuit_sft_v2 --traces-dir data/circuit_decoding/master_traces \
      --bank data/circuit_decoding/episode_bank_main --replay-rows 20
  "$PY" freeze_v2.py --sft-dir data/circuit_decoding/sft/circuit_sft_v2
  "$PY" freeze_v2.py --verify --sft-dir data/circuit_decoding/sft/circuit_sft_v2
fi

echo "== 3. training preflights (CPU; token scan + masking on the real tokenizer)"
TENV=/path/to/conda/envs/mtp_circuit_train
for T in elbo_eig elbo_random exact_bayes_eig; do
  "$TENV/bin/python" training/validate_training_setup_v2.py --config training/configs/${T}_v2_llama31_8b_lora_seed0.yaml \
      --slurm-script "$SCRIPTS/stage2_circuit_v2_train_${T}.sbatch" --report "$BUNDLE/training/${T}_v2_preflight_report.md"
done
echo "V2 DATA READY $(date)"
