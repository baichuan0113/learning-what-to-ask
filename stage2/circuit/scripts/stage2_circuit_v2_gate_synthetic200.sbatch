#!/bin/bash
#SBATCH --job-name=s2_circuit_v2_gate_synthetic200
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=08:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage2/circuit/hpc_bundle/logs/slurm_%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage2/circuit/hpc_bundle/logs/slurm_%x_%j.err
# Held-out synthetic gate (200 theta-disjoint synthetic_test rows, never trained on): base + 3 action-only students (v1) +
# 3 belief-scratchpad students (v2) under the v2 evaluator; then compare / report / gate_verdict (pre-specified rule in the
# config).  A non-zero exit (gate FAIL) blocks the dependent official-300 job.  Layout: GPUs 0-5 = the three v2 students,
# two shards each; GPU 6 = base then ELBO+EIG (v1); GPU 7 = ELBO+Random then Exact-Bayes+EIG (v1).  Resumable per episode.
#   sbatch /path/to/REPO_ROOT/scripts/stage2_circuit_v2_gate_synthetic200.sbatch
set -euo pipefail
ENV=/path/to/conda/envs/mtp_circuit_train
export PATH="$ENV/bin:$PATH"
PYTHON="$ENV/bin/python"
BUNDLE=/path/to/REPO_ROOT/stage2/circuit/hpc_bundle
CONFIG=$BUNDLE/evaluation/official_v2/configs/gate_synthetic200_7cond.yaml
OUT=$BUNDLE/outputs/stage2_circuit/eval_gate_synthetic200_7cond_seed0
EV="$PYTHON evaluation/official_v2/evaluate_official_circuit.py --config $CONFIG"
cd "$BUNDLE"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 MTP_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4
echo "job $SLURM_JOB_ID on $(hostname) start $(date)"
nvidia-smi -L
mkdir -p "$OUT/logs"
if [ -f "$OUT/overall_results.json" ]; then echo "gate evaluation already complete"; "$PYTHON" evaluation/official_v2/gate_verdict.py --config "$CONFIG"; exit $?; fi

echo "== 1. preflight"
"$PYTHON" evaluation/official_v2/preflight_v2.py --config "$CONFIG" --report "$OUT/logs/preflight_${SLURM_JOB_ID}.md"

echo "== 2. smoke (2 rows per condition, 4 GPUs in parallel)"
run_smoke() { CUDA_VISIBLE_DEVICES=$1 $EV --condition $2 --mode smoke > "$OUT/logs/smoke_$2.log" 2>&1; }
if [ ! -f "$OUT/smoke/exact_bayes_eig_v2_student/smoke_report.json" ]; then
  ( run_smoke 0 base && run_smoke 0 elbo_eig_student ) & P0=$!
  ( run_smoke 1 elbo_random_student && run_smoke 1 exact_bayes_eig_student ) & P1=$!
  ( run_smoke 2 elbo_eig_v2_student && run_smoke 2 elbo_random_v2_student ) & P2=$!
  ( run_smoke 3 exact_bayes_eig_v2_student ) & P3=$!
  S=0; for p in $P0 $P1 $P2 $P3; do wait $p || S=1; done
  tail -n 1 "$OUT"/logs/smoke_*.log
  [ "$S" -eq 0 ] || { echo "SMOKE FAILED -- aborting"; exit 2; }
fi
echo "smoke PASS for all seven conditions $(date)"

echo "== 3. full runs"
run_full() { CUDA_VISIBLE_DEVICES=$1 $EV --condition $2 --mode full ${3:+--shard $3} > "$OUT/logs/full_$2${3:+_shard${3%/*}}.log" 2>&1; }
( run_full 0 elbo_eig_v2_student 0/2 ) & PA=$!
( run_full 1 elbo_eig_v2_student 1/2 ) & PB=$!
( run_full 2 elbo_random_v2_student 0/2 ) & PC=$!
( run_full 3 elbo_random_v2_student 1/2 ) & PD=$!
( run_full 4 exact_bayes_eig_v2_student 0/2 ) & PE=$!
( run_full 5 exact_bayes_eig_v2_student 1/2 ) & PF=$!
( run_full 6 base && run_full 6 elbo_eig_student ) & PG=$!
( run_full 7 elbo_random_student && run_full 7 exact_bayes_eig_student ) & PH=$!
S=0; for p in $PA $PB $PC $PD $PE $PF $PG $PH; do wait $p || S=1; done
tail -n 1 "$OUT"/logs/full_*.log
[ "$S" -eq 0 ] || { echo "FULL RUN FAILED; re-submit to resume"; exit 1; }
for c in elbo_eig_v2_student elbo_random_v2_student exact_bayes_eig_v2_student; do
  [ -f "$OUT/$c/metrics.json" ] || $EV --condition $c --mode finalize
done
for c in base elbo_eig_student elbo_random_student exact_bayes_eig_student elbo_eig_v2_student elbo_random_v2_student exact_bayes_eig_v2_student; do
  n=$(wc -l < "$OUT/$c/trajectories.jsonl"); echo "$c: $n rows"; [ "$n" -eq 200 ] || { echo "STOP: $c has $n rows"; exit 4; }
done

echo "== 4. compare + report + gate verdict"
"$PYTHON" evaluation/official_v2/compare_multi_conditions.py --config "$CONFIG"
"$PYTHON" evaluation/official_v2/report_multi_evaluation.py --config "$CONFIG"
"$PYTHON" evaluation/official_v2/gate_verdict.py --config "$CONFIG" && echo "GATE COMPLETE PASS $(date)" || { echo "GATE COMPLETE FAIL $(date)"; exit 7; }
