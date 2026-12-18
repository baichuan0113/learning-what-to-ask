#!/bin/bash
#SBATCH --job-name=reb_tiebreak_data
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage2/rebuttal/logs/slurm_%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage2/rebuttal/logs/slurm_%x_%j.err
# Deterministic tie-break teacher (Review 2 Q1): roll out exact_bayes_eig_lowidx on the frozen train+val episodes, validate the
# traces, compile + validate the action-only SFT dataset, write the teacher report + manipulation check, freeze the new list.
set -euo pipefail
export MTP_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/path/to/conda/envs/mtp_circuit/bin/python
BUNDLE=/path/to/REPO_ROOT/stage2/circuit/hpc_bundle
cd "$BUNDLE"
BANK=$BUNDLE/data/circuit_decoding/episode_bank_main
OFFICIAL=$BUNDLE/data/circuit_decoding/official_test_manifest.json
TR=$BUNDLE/data/circuit_decoding/master_traces_tiebreak
SFT=$BUNDLE/data/circuit_decoding/sft/circuit_sft_v1_tiebreak
W=${SLURM_CPUS_PER_TASK:-8}
echo "job $SLURM_JOB_ID on $(hostname) start $(date) workers=$W"
echo "== 1. rollout (train, val)"
for split in train val; do
  "$PY" teacher_tiebreak.py generate --bank "$BANK" --split $split --replicate 0 --workers "$W" --chunk-size 64 --resume --out "$TR/$split/exact_bayes_eig_lowidx.jsonl"
done
echo "== 2. validate traces"
mkdir -p "$TR/reports"
"$PY" teacher_tiebreak.py validate-traces --traces-dir "$TR" --bank "$BANK" --splits train,val --official "$OFFICIAL" --out "$TR/reports/master_trace_qc.json"
echo "== 3. compile action-only SFT dataset"
"$PY" teacher_tiebreak.py compile --traces-dir "$TR" --out-dir "$SFT"
echo "== 4. validate SFT dataset"
"$PY" teacher_tiebreak.py validate-sft --sft-dir "$SFT" --traces-dir "$TR" --bank "$BANK" --out "$SFT/sft_qc.json"
echo "== 5. teacher report + manipulation check"
"$PY" /path/to/REPO_ROOT/stage2/rebuttal/tiebreak_teacher_report.py
echo "== 6. freeze"
"$PY" /path/to/REPO_ROOT/stage2/rebuttal/freeze_tiebreak.py
echo "TIEBREAK DATA COMPLETE $(date)"
