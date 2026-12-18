#!/bin/bash
#SBATCH --job-name=word_job1_elbo_eig_first100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# JOB 1 (collaborator): full pipeline for the ELBO+EIG v2 (letter-level scratchpad) student, evaluated on the FIRST 100 official rows.
#   cd <this bundle>; sbatch [--partition=<p> --account=<a>] collab/job1_elbo_eig_first100.sbatch
# Phases: env check -> CPU tests -> W-A (word pool, bank, Stage-1 regression, master traces x3 teachers, SFT v1 x4, freeze v1)
#   -> W-C2 (v2 SFT: feedback + check + spelled candidates, compiled from the frozen traces, QC, freeze v2)
#   -> train the ELBO+EIG v2 student (2 x A100, ~1 h) -> evaluate it on official rows 0-99 (both GPUs, ~1-1.5 h) -> collect.
# Resumable: re-submit after a timeout; finished phases are skipped.  Needs exactly 2 GPUs for training (recipe: 2 x 8 dialogues).
# Expected wall time ~2.5-3.5 h.  Output to send back: results_to_send/job1_<timestamp>.tar.gz
set -euo pipefail
BUNDLE="${WORD_BUNDLE:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$BUNDLE"
source collab/cluster_config.sh
[ -f collab/cluster_config.local.sh ] && source collab/cluster_config.local.sh
PY="$WORD_PYTHON"
mkdir -p logs outputs/stage2_word results_to_send
echo "job ${SLURM_JOB_ID:-?} on $(hostname) start $(date -u +%FT%TZ) bundle=$BUNDLE python=$PY base_model=$MTP_BASE_MODEL"
nvidia-smi -L || true
N_GPU=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU' || echo 0)
[ "$N_GPU" -ge 2 ] || { echo "STOP: job 1 needs 2 GPUs (got $N_GPU)"; exit 2; }

echo "== 0. environment"
"$PY" collab/check_env.py
echo "== 1. CPU tests"
"$PY" -m pytest tests training/tests -q -p no:cacheprovider
"$PY" -m pytest evaluation/official/tests -q -p no:cacheprovider
echo "== 2. W-A: pool, bank, Stage-1 regression, master traces, SFT, freeze v1"
"$PY" stage2_word_guess/run_pre_job_d.py --workers "$WORD_CPU_WORKERS"
grep -q "READY" docs/stage2_word_pre_job_d_report.md && ! grep -q "NOT READY" docs/stage2_word_pre_job_d_report.md
echo "== 2b. W-C2: v2 letter-level scratchpad SFT (compile from the frozen traces, QC, freeze v2; idempotent)"
"$PY" stage2_word_guess/run_v2_compile.py
grep -q "READY" docs/stage2_word_v2_compile_report.md && ! grep -q "NOT READY" docs/stage2_word_v2_compile_report.md

echo "== 3. train the ELBO+EIG v2 (letter-level scratchpad) student"
CONFIG=training/configs/elbo_eig_v2_llama31_8b_lora_seed0.yaml
OUT=outputs/stage2_word/elbo_eig_v2_llama31_8b_lora_seed0
if [ -f "$OUT/training_report.md" ] && grep -q "TRAINING COMPLETE" "$OUT/training_report.md"; then
  echo "adapter already trained: $OUT -> skip"
else
  "$PY" training/validate_training_setup.py --config "$CONFIG" --report "logs/job1_train_preflight_${SLURM_JOB_ID:-x}.md"
  CUDA_VISIBLE_DEVICES=0,1 "$PY" -m torch.distributed.run --rdzv-backend=c10d --rdzv-endpoint=localhost:29511 --nproc_per_node=2 training/train_sft.py --config "$CONFIG"
  CUDA_VISIBLE_DEVICES=0 "$PY" training/post_train_checks.py --config "$CONFIG"
  "$PY" training/write_training_report.py --config "$CONFIG"
  sha256sum "$OUT/adapter_final/adapter_model.safetensors" "$OUT/adapter_final/adapter_config.json" > "$OUT/adapter_final_sha256.txt"
  grep -q "TRAINING COMPLETE" "$OUT/training_report.md"
fi
grep "format smoke-test\|best eval loss\|wall-clock" "$OUT/training_report.md"

echo "== 4. evaluate the v2 student on the first 100 official rows"
ECFG=evaluation/official/configs/job1_official100_elbo_eig_v2.yaml
EOUT=outputs/stage2_word/eval_job1_official100_elbo_eig_v2_seed0
COND=elbo_eig_student_v2
EVAL="$PY evaluation/official/evaluate_official_word.py --config $ECFG"
mkdir -p "$EOUT/logs"
"$PY" evaluation/official/preflight.py --config "$ECFG" --skip-pytest --allow-partial-output --report "logs/job1_eval_preflight_${SLURM_JOB_ID:-x}.md"
if [ ! -f "$EOUT/$COND/metrics.json" ]; then
  CUDA_VISIBLE_DEVICES=0 $EVAL --condition "$COND" --mode smoke
  "$PY" - "$ECFG" "$N_GPU" "logs/job1_eval_tasks_${SLURM_JOB_ID:-x}.json" "$COND" "$EOUT" <<'PYEOF'
import json, os, sys
# the single student runs on every GPU of the job as shards (make_tasks would give a student one shard): shard it here
cfg, n, path, cond, eout = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
py = os.environ["WORD_PYTHON"]; b = os.getcwd()
tasks = [{"name": f"full:{cond}:shard{k}", "gpus": 1, "log": f"{b}/{eout}/logs/full_shard{k}.log",
          "cmd": f"cd {b}; {py} evaluation/official/evaluate_official_word.py --config {cfg} --condition {cond} --mode full --shard {k}/{n}"} for k in range(n)]
json.dump(tasks, open(path, "w"), indent=1)
print(f"[job1] {len(tasks)} eval shards for {cond}")
PYEOF
  "$PY" collab/run_tasks.py "logs/job1_eval_tasks_${SLURM_JOB_ID:-x}.json"
  $EVAL --condition "$COND" --mode finalize
fi
"$PY" evaluation/official/compare_multi_conditions.py --config "$ECFG"
"$PY" evaluation/official/report_multi_evaluation.py --config "$ECFG" > "$EOUT/logs/report.log"

echo "== 5. collect results"
"$PY" collab/collect_results.py --job job1 --eval "$EOUT" --training "$OUT"
echo "JOB1 COMPLETE $(date -u +%FT%TZ)"
