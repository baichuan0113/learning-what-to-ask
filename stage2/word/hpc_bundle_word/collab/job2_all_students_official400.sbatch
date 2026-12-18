#!/bin/bash
#SBATCH --job-name=word_job2_all_students_official400
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# JOB 2 (collaborator): every student on ALL 400 official rows (+ the 400 synthetic_test rows for the students).
#   cd <this bundle>; sbatch [--partition=<p> --account=<a>] collab/job2_all_students_official400.sbatch
# Phases: env check -> CPU tests -> W-A (skipped if job 1 froze v1) -> train the missing students (ELBO+Random, Exact Bayes+EIG,
#   ELBO+EIG action-only; ELBO+EIG too if job 1 did not run), 2 GPUs each, in parallel over the job's GPUs -> evaluate
#   base + 4 students on the 400 official rows (the base is sharded over all GPUs) and the 4 students on synthetic_test -> compare,
#   report, collect.  Works with 2-8 GPUs (fewer GPUs = longer); resumable (re-submit after a timeout, finished parts are skipped).
# Expected wall time with 8 x A100: ~8-11 h (v2 students generate ~84 s per episode).  Output to send back: results_to_send/job2_<timestamp>.tar.gz
set -euo pipefail
BUNDLE="${WORD_BUNDLE:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$BUNDLE"
source collab/cluster_config.sh
[ -f collab/cluster_config.local.sh ] && source collab/cluster_config.local.sh
PY="$WORD_PYTHON"
export WORD_PYTHON="$PY"
mkdir -p logs outputs/stage2_word results_to_send
J="${SLURM_JOB_ID:-x}"
echo "job $J on $(hostname) start $(date -u +%FT%TZ) bundle=$BUNDLE python=$PY base_model=$MTP_BASE_MODEL"
nvidia-smi -L || true
N_GPU=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU' || echo 0)
[ "$N_GPU" -ge 2 ] || { echo "STOP: job 2 needs at least 2 GPUs (got $N_GPU)"; exit 2; }

echo "== 0. environment"
"$PY" collab/check_env.py
echo "== 1. CPU tests"
"$PY" -m pytest tests training/tests -q -p no:cacheprovider
"$PY" -m pytest evaluation/official/tests -q -p no:cacheprovider
echo "== 2. W-A (idempotent)"
"$PY" stage2_word_guess/run_pre_job_d.py --workers "$WORD_CPU_WORKERS"
grep -q "READY" docs/stage2_word_pre_job_d_report.md && ! grep -q "NOT READY" docs/stage2_word_pre_job_d_report.md
echo "== 2b. W-C2: v2 letter-level scratchpad SFT (idempotent)"
"$PY" stage2_word_guess/run_v2_compile.py
grep -q "READY" docs/stage2_word_v2_compile_report.md && ! grep -q "NOT READY" docs/stage2_word_v2_compile_report.md

echo "== 3. train the missing students (2 GPUs each, parallel over $N_GPU GPUs): three v2 letter-scratchpad students + the action-only ablation"
CONFIGS="training/configs/elbo_eig_v2_llama31_8b_lora_seed0.yaml training/configs/elbo_random_v2_llama31_8b_lora_seed0.yaml training/configs/exact_eig_v2_llama31_8b_lora_seed0.yaml training/configs/elbo_eig_action_only_llama31_8b_lora_seed0.yaml"
"$PY" collab/make_tasks.py train --configs $CONFIGS --out "logs/job2_train_tasks_$J.json"
"$PY" collab/run_tasks.py "logs/job2_train_tasks_$J.json"
for d in elbo_eig_v2 elbo_random_v2 exact_eig_v2 elbo_eig_action_only; do
  grep -q "TRAINING COMPLETE" "outputs/stage2_word/${d}_llama31_8b_lora_seed0/training_report.md" || { echo "STOP: $d not trained"; exit 3; }
  echo "$d: $(grep 'format smoke-test\|best eval loss' outputs/stage2_word/${d}_llama31_8b_lora_seed0/training_report.md | tr '\n' ' ')"
done

run_eval() {   # config  label
  local ECFG=$1 LABEL=$2
  local EOUT; EOUT=$("$PY" -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['output_dir'])" "$ECFG")
  mkdir -p "$EOUT/logs"
  if [ -f "$EOUT/overall_results.json" ]; then echo "$LABEL: already complete -> skip"; return 0; fi
  # --allow-partial-smoke (added 2026-09-15 after Slurm 530542 stopped here): the action-only ablation's training smoke-test was PARTIAL
  # (one non-vocabulary 4-letter guess in 17 judged prefixes -> WARN, not a stop; the evaluator scores an invalid attempt as a consumed turn)
  "$PY" evaluation/official/preflight.py --config "$ECFG" --skip-pytest --allow-partial-output --allow-partial-smoke --report "logs/job2_${LABEL}_preflight_$J.md"
  if [ ! -d "$EOUT/smoke" ]; then
    "$PY" collab/make_tasks.py eval --config "$ECFG" --phase smoke --out "logs/job2_${LABEL}_smoke_tasks_$J.json"
    "$PY" collab/run_tasks.py "logs/job2_${LABEL}_smoke_tasks_$J.json"
  fi
  "$PY" collab/make_tasks.py eval --config "$ECFG" --phase full --n-gpu "$N_GPU" --out "logs/job2_${LABEL}_full_tasks_$J.json"
  "$PY" collab/run_tasks.py "logs/job2_${LABEL}_full_tasks_$J.json"
  for c in $("$PY" -c "import yaml,sys; print(' '.join(yaml.safe_load(open(sys.argv[1]))['conditions']))" "$ECFG"); do
    [ -f "$EOUT/$c/metrics.json" ] || "$PY" evaluation/official/evaluate_official_word.py --config "$ECFG" --condition "$c" --mode finalize
  done
  "$PY" evaluation/official/compare_multi_conditions.py --config "$ECFG"
  "$PY" evaluation/official/report_multi_evaluation.py --config "$ECFG" > "$EOUT/logs/report.log"
}
echo "== 4. official 400 rows, 5 conditions"
run_eval evaluation/official/configs/official400_5cond.yaml official400
echo "== 5. synthetic_test 400 rows, 4 students"
run_eval evaluation/official/configs/synthetic400_4students.yaml synthetic400

echo "== 6. collect results"
"$PY" collab/collect_results.py --job job2 --with-adapters \
  --eval outputs/stage2_word/eval_official400_5cond_seed0 --eval outputs/stage2_word/eval_synthetic400_students_seed0 \
  --training outputs/stage2_word/elbo_eig_v2_llama31_8b_lora_seed0 --training outputs/stage2_word/elbo_random_v2_llama31_8b_lora_seed0 \
  --training outputs/stage2_word/exact_eig_v2_llama31_8b_lora_seed0 --training outputs/stage2_word/elbo_eig_action_only_llama31_8b_lora_seed0
echo "JOB2 COMPLETE $(date -u +%FT%TZ)"
