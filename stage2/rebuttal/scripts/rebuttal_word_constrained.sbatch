#!/bin/bash
#SBATCH --job-name=reb_word_constrained
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage2/rebuttal/logs/slurm_%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage2/rebuttal/logs/slurm_%x_%j.err
# DIAGNOSTIC (rebuttal 2026-11-11): Word Guess student re-run with vocabulary-constrained repair of invalid <attempt> turns
# (evaluation/official/diagnostics/constrained_attempt_rerun.py).  Writes to outputs/stage2_word/diag_constrained_attempt/,
# never into an official evaluation directory.  Env: CFG (config, relative to the bundle), COND (condition), LIMIT (rows),
# OFFICIAL (official unconstrained condition dir, relative to the bundle), NSHARD (default = visible GPUs).
set -euo pipefail
: "${CFG:?}" ; : "${COND:?}" ; : "${LIMIT:?}" ; : "${OFFICIAL:?}"
ENV=/path/to/conda/envs/mtp_circuit_train
export PATH="$ENV/bin:$PATH"
PYTHON="$ENV/bin/python"
BUNDLE=/path/to/REPO_ROOT/stage2/word/hpc_bundle_word
cd "$BUNDLE"
CONFIG="$BUNDLE/$CFG"
export MTP_BASE_MODEL="$("$PYTHON" -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['base_model'])" "$CONFIG")"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 MTP_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4
NGPU=$(nvidia-smi -L | grep -c '^GPU'); [ "$NGPU" -ge 1 ] || { echo "STOP: no GPU visible"; exit 6; }
NSHARD=${NSHARD:-$NGPU}
EV="$PYTHON evaluation/official/diagnostics/constrained_attempt_rerun.py --config $CONFIG --condition $COND --limit $LIMIT"
NAME=$(basename "$CFG" .yaml)
LOGD="$BUNDLE/outputs/stage2_word/diag_constrained_attempt/$NAME/$COND/logs"; mkdir -p "$LOGD"
echo "job $SLURM_JOB_ID on $(hostname) start $(date) config=$CFG condition=$COND limit=$LIMIT shards=$NSHARD official=$OFFICIAL base_model=$MTP_BASE_MODEL"
nvidia-smi -L
echo "== 1. constrained re-run ($NSHARD shards)"
PIDS=()
for k in $(seq 0 $((NSHARD - 1))); do
  ( CUDA_VISIBLE_DEVICES=$k $EV --mode full --shard $k/$NSHARD > "$LOGD/full_shard${k}.log" 2>&1 ) & PIDS+=($!)
done
S=0; for p in "${PIDS[@]}"; do wait $p || S=1; done
for f in "$LOGD"/full_shard*.log; do echo "$(basename $f): $(tail -n 1 $f | cut -c1-160)"; done
[ "$S" -eq 0 ] || { echo "SHARD FAILED; re-submit to resume"; exit 1; }
echo "== 2. finalize + paired comparison with the official run"
$EV --mode finalize --official-dir "$BUNDLE/$OFFICIAL"
echo "WORD CONSTRAINED DIAGNOSTIC COMPLETE $NAME $COND $(date)"
