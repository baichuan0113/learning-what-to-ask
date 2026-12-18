#!/bin/bash
#SBATCH --job-name=reb_eval_word
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=24:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage2/rebuttal/logs/slurm_%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage2/rebuttal/logs/slurm_%x_%j.err
# REBUTTAL (2026-11-10): generic word evaluation of ONE generated config (first-N official rows) under the frozen evaluation/official
# evaluator (protocol v1 for base / action-only, v2 for the letter-scratchpad students).  Steps as collab/job3 run_eval: preflight ->
# smoke -> sharded full runs -> finalize -> within-run paired comparisons -> report.  Resumable per episode.
# SHARDS = "cond:n,cond:n,..." (sum <= 8).  MTP_BASE_MODEL is set to the config's base_model (guard).
#   sbatch --export=ALL,CFG=evaluation/official/configs/<name>.yaml,SHARDS="base:3,elbo_eig_action_only_student:2,elbo_eig_student_v2:3" \
#          --job-name=reb_eval_word_<name> /path/to/REPO_ROOT/stage2/rebuttal/scripts/rebuttal_eval_word.sbatch
set -euo pipefail
: "${CFG:?CFG=<evaluation config, relative to the bundle>}"
: "${SHARDS:?SHARDS=cond:n,cond:n}"
ENV=/path/to/conda/envs/mtp_circuit_train
export PATH="$ENV/bin:$PATH"
PYTHON="$ENV/bin/python"
BUNDLE=/path/to/REPO_ROOT/stage2/word/hpc_bundle_word
cd "$BUNDLE"
CONFIG="$BUNDLE/$CFG"
OUT="$BUNDLE/$("$PYTHON" -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['output_dir'])" "$CONFIG")"
N_ROWS=$("$PYTHON" -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['expected_rows'])" "$CONFIG")
CONDS=$("$PYTHON" -c "import yaml,sys; print(' '.join(yaml.safe_load(open(sys.argv[1]))['conditions']))" "$CONFIG")
export MTP_BASE_MODEL="$("$PYTHON" -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['base_model'])" "$CONFIG")"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
EV="$PYTHON evaluation/official/evaluate_official_word.py --config $CONFIG"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 MTP_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4
echo "job $SLURM_JOB_ID on $(hostname) start $(date) config=$CFG rows=$N_ROWS conds=[$CONDS] shards=$SHARDS base_model=$MTP_BASE_MODEL"
nvidia-smi -L
NGPU=$(nvidia-smi -L | grep -c '^GPU'); [ "$NGPU" -ge 1 ] || { echo "STOP: no GPU visible"; exit 6; }
mkdir -p "$OUT/logs"
if [ -f "$OUT/overall_results.json" ]; then echo "STOP: $OUT already complete"; exit 3; fi

echo "== 1. preflight"
"$PYTHON" evaluation/official/preflight.py --config "$CONFIG" --skip-pytest --allow-partial-output --allow-partial-smoke \
    --report "$OUT/logs/preflight_${SLURM_JOB_ID}.md"

echo "== 2. smoke (one GPU per condition, in parallel)"
g=0; PIDS=()
for c in $CONDS; do
  if ! "$PYTHON" -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["status"]!="PASS")' "$OUT/smoke/$c/smoke_report.json" 2>/dev/null; then   # (re)run unless a PASS report exists
    ( CUDA_VISIBLE_DEVICES=$g $EV --condition $c --mode smoke > "$OUT/logs/smoke_$c.log" 2>&1 ) & PIDS+=($!)
    g=$(( (g + 1) % NGPU ))
  fi
done
S=0; for p in "${PIDS[@]:-}"; do [ -n "$p" ] && { wait $p || S=1; }; done
for c in $CONDS; do echo "smoke $c: $(tail -n 1 "$OUT/logs/smoke_$c.log" 2>/dev/null | cut -c1-200)"; done
[ "$S" -eq 0 ] || { echo "SMOKE FAILED -- aborting"; exit 2; }

echo "== 3. full runs (sharded)"
g=0; PIDS=()
IFS=',' read -ra SPEC <<< "$SHARDS"
for item in "${SPEC[@]}"; do
  c=${item%%:*}; n=${item##*:}
  if [ -f "$OUT/$c/metrics.json" ]; then echo "$c already finalized -> skip"; continue; fi
  for k in $(seq 0 $((n - 1))); do
    ( CUDA_VISIBLE_DEVICES=$g $EV --condition $c --mode full --shard $k/$n > "$OUT/logs/full_${c}_shard${k}.log" 2>&1 ) & PIDS+=($!)
    g=$(( g + 1 ))
  done
done
[ "$g" -le "$NGPU" ] || { echo "STOP: $g shards requested for $NGPU GPUs"; exit 5; }
S=0; for p in "${PIDS[@]:-}"; do [ -n "$p" ] && { wait $p || S=1; }; done
for f in "$OUT"/logs/full_*.log; do echo "$(basename $f): $(tail -n 1 $f | cut -c1-160)"; done
[ "$S" -eq 0 ] || { echo "FULL RUN FAILED; re-submit to resume"; exit 1; }

echo "== 4. finalize"
for c in $CONDS; do
  [ -f "$OUT/$c/metrics.json" ] || $EV --condition $c --mode finalize
  n=$(wc -l < "$OUT/$c/trajectories.jsonl"); echo "$c: $n rows"; [ "$n" -eq "$N_ROWS" ] || { echo "STOP: $c has $n rows"; exit 4; }
done

echo "== 5. within-run paired comparisons + report"
"$PYTHON" evaluation/official/compare_multi_conditions.py --config "$CONFIG"
"$PYTHON" evaluation/official/report_multi_evaluation.py --config "$CONFIG" > "$OUT/logs/report.log" || echo "(report script failed; overall_results.json is complete)"
"$PYTHON" -m pip list --format=freeze 2>/dev/null > "$OUT/environment.txt" || true
echo "REBUTTAL WORD EVAL COMPLETE $(basename $CFG .yaml) $(date)"
