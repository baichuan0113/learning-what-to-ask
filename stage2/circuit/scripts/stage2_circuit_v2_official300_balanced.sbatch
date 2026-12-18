#!/bin/bash
#SBATCH --job-name=s2_circuit_v2_official300_bal
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=16:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage2/circuit/hpc_bundle/logs/slurm_%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage2/circuit/hpc_bundle/logs/slurm_%x_%j.err
# Official-300 evaluation of the three belief-scratchpad (v2) students (protocol v2) under the v2 evaluator, AFTER the
# held-out synthetic gate passed (checked by the preflight).  BALANCED layout (written 2026-09-19 after the gate smoke measured
# 272 s / episode for the v2 students: the original 3 / 3 / 2 layout puts 150 rows = 11.3 h on each Exact-Bayes+EIG lane, over its
# 10 h limit).  Here every GPU g runs shard g/8 of ELBO+EIG v2, then of ELBO+Random v2, then of Exact-Bayes+EIG v2
# (111-114 rows per lane, ~8.6 h).  Same config, evaluator, rows and output directory as stage2_circuit_v2_official300.sbatch;
# also serves as its RESUME script (rows already on disk are skipped).  Never run the two scripts at the same time.
# Then finalize, within-run comparison, cross-run paired statistics against Job E4 (base + action-only students, same rows),
# report.  Resumable per episode (re-submit on timeout).
#   sbatch --dependency=afterok:<gate job id> /path/to/REPO_ROOT/scripts/stage2_circuit_v2_official300_balanced.sbatch
set -euo pipefail
ENV=/path/to/conda/envs/mtp_circuit_train
export PATH="$ENV/bin:$PATH"
PYTHON="$ENV/bin/python"
BUNDLE=/path/to/REPO_ROOT/stage2/circuit/hpc_bundle
CONFIG=$BUNDLE/evaluation/official_v2/configs/official300_v2_3cond.yaml
GATE_OUT=$BUNDLE/outputs/stage2_circuit/eval_gate_synthetic200_7cond_seed0
OUT=$BUNDLE/outputs/stage2_circuit/eval_official300_v2_3cond_seed0
EV="$PYTHON evaluation/official_v2/evaluate_official_circuit.py --config $CONFIG"
cd "$BUNDLE"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 MTP_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4
echo "job $SLURM_JOB_ID on $(hostname) start $(date)"
nvidia-smi -L
mkdir -p "$OUT/logs"
if [ -f "$OUT/overall_results.json" ]; then echo "STOP: $OUT already complete"; exit 3; fi

echo "== 1. preflight (requires the synthetic gate PASS)"
"$PYTHON" evaluation/official_v2/preflight_v2.py --config "$CONFIG" --report "$OUT/logs/preflight_${SLURM_JOB_ID}.md" --require-gate-pass "$GATE_OUT"
echo "official manifest: $(sha256sum data/circuit_decoding/official_test_manifest.json | cut -c1-16)"

echo "== 2. smoke"
run_smoke() { CUDA_VISIBLE_DEVICES=$1 $EV --condition $2 --mode smoke > "$OUT/logs/smoke_$2.log" 2>&1; }
if [ ! -f "$OUT/smoke/exact_bayes_eig_v2_student/smoke_report.json" ]; then
  ( run_smoke 0 elbo_eig_v2_student ) & P0=$!
  ( run_smoke 1 elbo_random_v2_student ) & P1=$!
  ( run_smoke 2 exact_bayes_eig_v2_student ) & P2=$!
  S=0; for p in $P0 $P1 $P2; do wait $p || S=1; done
  tail -n 1 "$OUT"/logs/smoke_*.log
  [ "$S" -eq 0 ] || { echo "SMOKE FAILED -- aborting"; exit 2; }
fi

echo "== 3. full runs (8 balanced lanes: GPU g runs shard g/8 of each condition in turn)"
CONDS="elbo_eig_v2_student elbo_random_v2_student exact_bayes_eig_v2_student"
run_lane() {  # $1 = GPU index = shard index
  for c in $CONDS; do
    if [ -f "$OUT/$c/metrics.json" ]; then echo "lane $1: $c already finalized -> skip"; continue; fi
    CUDA_VISIBLE_DEVICES=$1 $EV --condition $c --mode full --shard $1/8 > "$OUT/logs/full_${c}_shard${1}of8_${SLURM_JOB_ID}.log" 2>&1 || return 1
  done
}
PIDS=""
for g in 0 1 2 3 4 5 6 7; do ( run_lane $g ) & PIDS="$PIDS $!"; done
S=0; for p in $PIDS; do wait $p || S=1; done
tail -n 1 "$OUT"/logs/full_*.log
[ "$S" -eq 0 ] || { echo "FULL RUN FAILED; re-submit to resume"; exit 1; }
for c in elbo_eig_v2_student elbo_random_v2_student exact_bayes_eig_v2_student; do
  [ -f "$OUT/$c/metrics.json" ] || $EV --condition $c --mode finalize
  n=$(wc -l < "$OUT/$c/trajectories.jsonl"); echo "$c: $n rows"; [ "$n" -eq 300 ] || { echo "STOP: $c has $n rows"; exit 4; }
done

echo "== 4. comparisons + report"
"$PYTHON" evaluation/official_v2/compare_multi_conditions.py --config "$CONFIG"
"$PYTHON" evaluation/official_v2/compare_runs.py --config "$CONFIG" \
    --other-dir outputs/stage2_circuit/eval_official300_4cond_seed0 \
    --pairs "elbo_eig_v2_student:elbo_eig_student,elbo_random_v2_student:elbo_random_student,exact_bayes_eig_v2_student:exact_bayes_eig_student,elbo_eig_v2_student:base,elbo_random_v2_student:base,exact_bayes_eig_v2_student:base" \
    --other-display "base=Base Llama-3.1-8B-Instruct,elbo_eig_student=8B <- ELBO+EIG (action-only),elbo_random_student=8B <- ELBO+Random (action-only),exact_bayes_eig_student=8B <- Exact-Bayes+EIG (action-only)"
"$PYTHON" evaluation/official_v2/report_multi_evaluation.py --config "$CONFIG"
"$PYTHON" -m pip list --format=freeze 2>/dev/null > "$OUT/environment.txt" || true
echo "OFFICIAL300 V2 COMPLETE $(date)"
