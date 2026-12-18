#!/bin/bash
#SBATCH --job-name=word_job3_action_only_students
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# JOB 3 (2026-09-19): the two remaining ACTION-ONLY students (teachers ELBO+Random and Exact Bayes+EIG), trained with exactly the
# recipe of the job-2 ELBO+EIG action-only ablation (same LoRA / epochs / batch / seed; datasets compiled by the frozen v1 compiler
# from the frozen v1 master traces, variant action_only), then evaluated on the 400 official rows (7 conditions:
# evaluation/official/configs/official400_7cond.yaml) and the 400 synthetic_test rows (6 students: synthetic400_6students.yaml)
# with paired statistics against EVERY existing condition.  The finished job-2 conditions (base, three v2 students, ELBO+EIG
# action-only; Slurm 530901) are NOT generated again: collab/reuse_conditions.py verifies the finished run (same rows, adapter
# hashes, protocols, decoding, frozen environment code) and copies its per-episode outputs into the new output dirs; the smoke
# phase re-generates rows 0-1 of EVERY condition and must reproduce the reused episodes bit-exactly (greedy decoding), otherwise
# the job stops.  Submit from the bundle root:
#   cd /path/to/REPO_ROOT/stage2/word/hpc_bundle_word && sbatch --partition=batch --account=YOUR_SLURM_ACCOUNT collab/job3_action_only_students.sbatch
# Phases: 0 env -> 1 CPU tests -> 2 W-A verify (frozen v1, idempotent) -> 2b W-C2 verify (frozen v2, idempotent) -> 2c compile + QC +
#   freeze the two action-only datasets (stage2_word_guess/run_action_only_compile.py, idempotent) -> 3 train the two students
#   (2 GPUs each, in parallel; ~30 min) -> 4 official 400 rows: preflight, smoke (7 conditions), reuse verify / copy / smoke-check,
#   full for the two new students (sharded over the GPUs), finalize, compare, report -> 5 the same on synthetic_test (6 students)
#   -> 6 collect.  Resumable: re-submit after a timeout; finished parts are skipped (trained adapters, copied conditions, completed
#   evaluations; the evaluator resumes per episode).  Expected wall time with 4 x A100: ~3-4 h (action-only students generate ~18-30 s
#   per episode; the v2 smoke rows take ~3 min per condition).  Output to send back: results_to_send/job3_<timestamp>.tar.gz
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
[ "$N_GPU" -ge 2 ] || { echo "STOP: job 3 needs at least 2 GPUs (got $N_GPU)"; exit 2; }

echo "== 0. environment"
"$PY" collab/check_env.py
echo "== 1. CPU tests"
"$PY" -m pytest tests training/tests -q -p no:cacheprovider
"$PY" -m pytest evaluation/official/tests -q -p no:cacheprovider
echo "== 2. W-A (idempotent: frozen v1 verifies -> skipped)"
"$PY" stage2_word_guess/run_pre_job_d.py --workers "$WORD_CPU_WORKERS"
grep -q "READY" docs/stage2_word_pre_job_d_report.md && ! grep -q "NOT READY" docs/stage2_word_pre_job_d_report.md
echo "== 2b. W-C2: v2 letter-level scratchpad SFT (idempotent: frozen v2 verifies -> skipped)"
"$PY" stage2_word_guess/run_v2_compile.py
grep -q "READY" docs/stage2_word_v2_compile_report.md && ! grep -q "NOT READY" docs/stage2_word_v2_compile_report.md
echo "== 2c. action-only SFT for ELBO+Random / Exact Bayes+EIG: compile + QC + freeze word_pre_job_d_v1_action_only (idempotent)"
"$PY" stage2_word_guess/run_action_only_compile.py
grep -q "READY" docs/stage2_word_action_only_compile_report.md && ! grep -q "NOT READY" docs/stage2_word_action_only_compile_report.md

echo "== 3. train the two action-only students (2 GPUs each, parallel over $N_GPU GPUs; identical recipe to elbo_eig_action_only)"
CONFIGS="training/configs/elbo_random_action_only_llama31_8b_lora_seed0.yaml training/configs/exact_eig_action_only_llama31_8b_lora_seed0.yaml"
"$PY" collab/make_tasks.py train --configs $CONFIGS --out "logs/job3_train_tasks_$J.json"
"$PY" collab/run_tasks.py "logs/job3_train_tasks_$J.json"
for d in elbo_random_action_only exact_eig_action_only; do
  grep -q "TRAINING COMPLETE" "outputs/stage2_word/${d}_llama31_8b_lora_seed0/training_report.md" || { echo "STOP: $d not trained"; exit 3; }
  echo "$d: $(grep 'format smoke-test\|best eval loss' outputs/stage2_word/${d}_llama31_8b_lora_seed0/training_report.md | tr '\n' ' ')"
done

run_eval() {   # config  label
  local ECFG=$1 LABEL=$2
  local EOUT; EOUT=$("$PY" -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['output_dir'])" "$ECFG")
  local CONDS; CONDS=$("$PY" -c "import yaml,sys; print(' '.join(yaml.safe_load(open(sys.argv[1]))['conditions']))" "$ECFG")
  mkdir -p "$EOUT/logs"
  if [ -f "$EOUT/overall_results.json" ]; then echo "$LABEL: already complete -> skip"; return 0; fi
  # --allow-partial-smoke (job 2, 2026-09-15): an action-only student's training smoke-test may be PARTIAL (a non-vocabulary guess in
  # some judged prefixes) -> WARN, not a stop; the evaluator scores an invalid attempt as a consumed turn.
  # The preflight refuses an output dir that already holds a completed condition; on a resume pass the reused (copied) conditions are
  # such completed conditions, so the preflight runs on the first pass only (the evaluator re-checks every hash per shard anyway).
  if ls "$EOUT"/*/metrics.json >/dev/null 2>&1; then
    echo "$LABEL: completed conditions present (resume) -> preflight skipped (it ran on the first pass: logs/job3_${LABEL}_preflight_*.md)"
  else
    "$PY" evaluation/official/preflight.py --config "$ECFG" --skip-pytest --allow-partial-output --allow-partial-smoke --report "logs/job3_${LABEL}_preflight_$J.md"
  fi
  local NEED_SMOKE=0
  for c in $CONDS; do [ -f "$EOUT/smoke/$c/smoke_report.json" ] || NEED_SMOKE=1; done
  if [ "$NEED_SMOKE" = 1 ]; then
    echo "$LABEL: smoke (2 rows for every condition, the reused ones included -- they must reproduce the reused episodes)"
    "$PY" collab/make_tasks.py eval --config "$ECFG" --phase smoke --out "logs/job3_${LABEL}_smoke_tasks_$J.json"
    "$PY" collab/run_tasks.py "logs/job3_${LABEL}_smoke_tasks_$J.json"
  fi
  echo "$LABEL: reuse of the finished job-2 conditions (verify -> copy -> smoke-check; any mismatch stops the job)"
  "$PY" collab/reuse_conditions.py --config "$ECFG" --mode verify
  "$PY" collab/reuse_conditions.py --config "$ECFG" --mode copy
  "$PY" collab/reuse_conditions.py --config "$ECFG" --mode smoke-check
  echo "$LABEL: full rows for the conditions without metrics.json (the two new students), sharded over $N_GPU GPUs"
  "$PY" collab/make_tasks.py eval --config "$ECFG" --phase full --n-gpu "$N_GPU" --out "logs/job3_${LABEL}_full_tasks_$J.json"
  "$PY" collab/run_tasks.py "logs/job3_${LABEL}_full_tasks_$J.json"
  for c in $CONDS; do
    [ -f "$EOUT/$c/metrics.json" ] || "$PY" evaluation/official/evaluate_official_word.py --config "$ECFG" --condition "$c" --mode finalize
  done
  "$PY" evaluation/official/compare_multi_conditions.py --config "$ECFG"
  "$PY" evaluation/official/report_multi_evaluation.py --config "$ECFG" > "$EOUT/logs/report.log"
}
echo "== 4. official 400 rows, 7 conditions (5 reused from job 2 + the two new action-only students)"
run_eval evaluation/official/configs/official400_7cond.yaml official400
echo "== 5. synthetic_test 400 rows, 6 students (4 reused from job 2 + the two new action-only students)"
run_eval evaluation/official/configs/synthetic400_6students.yaml synthetic400

echo "== 6. collect results"
"$PY" collab/collect_results.py --job job3 --with-adapters \
  --eval outputs/stage2_word/eval_official400_7cond_seed0 --eval outputs/stage2_word/eval_synthetic400_6students_seed0 \
  --training outputs/stage2_word/elbo_random_action_only_llama31_8b_lora_seed0 --training outputs/stage2_word/exact_eig_action_only_llama31_8b_lora_seed0
echo "JOB3 COMPLETE $(date -u +%FT%TZ)"
