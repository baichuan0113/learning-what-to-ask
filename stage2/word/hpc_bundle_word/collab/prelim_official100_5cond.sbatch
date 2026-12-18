#!/bin/bash
#SBATCH --job-name=word_prelim_official100_5cond
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# PRELIMINARY RESULT (2026-09-15, user request): base + the four trained students on official rows 0-99 (the job-1 rows) under one
# frozen evaluator (evaluation/official/configs/prelim_official100_5cond.yaml), before the full 400-row job 2 (Slurm 530901) runs.
# Evaluation only: every adapter must already be trained (job 2's phase 3, Slurm 530542).
# Sized for the SuperPOD 'short' partition (per user: 1 running job, <= 2 GPUs, <= 4 h).  The work is ~9-16 GPU-h (three v2 students
# ~2.3 GPU-h each, action-only ~0.3, base ~2-9), so submit it as a CHAIN of identical jobs; each one is idempotent (completed conditions are
# finalized and skipped, unfinished conditions resume per episode -- one atomic JSON per row) and the job that finishes the last row
# also runs finalize / compare / report / collect:
#   cd <bundle>
#   A=$(sbatch --parsable --partition=short --account=<a> collab/prelim_official100_5cond.sbatch)
#   B=$(sbatch --parsable --partition=short --account=<a> --dependency=afterany:$A collab/prelim_official100_5cond.sbatch)
#   C=$(sbatch --parsable --partition=short --account=<a> --dependency=afterany:$B collab/prelim_official100_5cond.sbatch)
# A job that finds everything complete exits in ~2 min.  Task order: students first (2 shards each), base shards back-fill.
set -euo pipefail
BUNDLE="${WORD_BUNDLE:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$BUNDLE"
source collab/cluster_config.sh
[ -f collab/cluster_config.local.sh ] && source collab/cluster_config.local.sh
PY="$WORD_PYTHON"
J="${SLURM_JOB_ID:-x}"
mkdir -p logs outputs/stage2_word results_to_send
echo "job $J on $(hostname) start $(date -u +%FT%TZ) bundle=$BUNDLE python=$PY base_model=$MTP_BASE_MODEL"
nvidia-smi -L || true
N_GPU=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU' || echo 0)
[ "$N_GPU" -ge 1 ] || { echo "STOP: no GPU visible"; exit 2; }

echo "== 0. environment"
"$PY" collab/check_env.py
for d in elbo_eig_v2 elbo_random_v2 exact_eig_v2 elbo_eig_action_only; do
  grep -q "TRAINING COMPLETE" "outputs/stage2_word/${d}_llama31_8b_lora_seed0/training_report.md" || { echo "STOP: $d not trained"; exit 3; }
done

ECFG=evaluation/official/configs/prelim_official100_5cond.yaml
EOUT=$("$PY" -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['output_dir'])" "$ECFG")
N_ROWS=$("$PY" -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['expected_rows'])" "$ECFG")
CONDS=$("$PY" -c "import yaml,sys; print(' '.join(yaml.safe_load(open(sys.argv[1]))['conditions']))" "$ECFG")
EVAL="$PY evaluation/official/evaluate_official_word.py --config $ECFG"
mkdir -p "$EOUT/logs"
if [ -f "$EOUT/overall_results.json" ]; then
  echo "evaluation already complete: $EOUT -> skip"
else
  echo "== 1. preflight"
  "$PY" evaluation/official/preflight.py --config "$ECFG" --skip-pytest --allow-partial-output --allow-partial-smoke --report "logs/prelim_preflight_$J.md"
  echo "== 1b. finalize any condition whose $N_ROWS episodes are already on disk (a previous job of the chain ran them)"
  for c in $CONDS; do
    if [ ! -f "$EOUT/$c/metrics.json" ] && [ -d "$EOUT/$c/episodes" ] && [ "$(ls "$EOUT/$c/episodes" | grep -c '^row_.*\.json$')" -ge "$N_ROWS" ]; then
      $EVAL --condition "$c" --mode finalize
    fi
  done
  if [ ! -d "$EOUT/smoke" ]; then
    echo "== 2. smoke (2 rows per condition)"
    "$PY" collab/make_tasks.py eval --config "$ECFG" --phase smoke --out "logs/prelim_smoke_tasks_$J.json"
    "$PY" collab/run_tasks.py "logs/prelim_smoke_tasks_$J.json"
  fi
  echo "== 3. full: official rows 0-$((N_ROWS-1)), $(echo $CONDS | wc -w) conditions on $N_GPU GPU(s); shards sized for 4 x N_GPU (students first, base back-fills)"
  "$PY" collab/make_tasks.py eval --config "$ECFG" --phase full --n-gpu $((N_GPU*4)) --out "logs/prelim_full_tasks_$J.json"
  "$PY" collab/run_tasks.py "logs/prelim_full_tasks_$J.json"
  echo "== 4. finalize, compare, report"
  for c in $CONDS; do
    [ -f "$EOUT/$c/metrics.json" ] || $EVAL --condition "$c" --mode finalize
  done
  "$PY" evaluation/official/compare_multi_conditions.py --config "$ECFG"
  "$PY" evaluation/official/report_multi_evaluation.py --config "$ECFG" > "$EOUT/logs/report.log"
fi
echo "== 5. collect results"
"$PY" collab/collect_results.py --job prelim --eval "$EOUT"
echo "PRELIM COMPLETE $(date -u +%FT%TZ)"
