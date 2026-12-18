#!/bin/bash
# Generic body of a Stage-3 evaluation job (stage3 plan rev 2): TASK, CONFIG and WALL_LIMIT_S are exported by the sbatch wrapper.
# Phases: in-job preflight (CPU) -> smoke (one GPU per condition) -> runtime projection (STOP if it does not fit) -> full run
# (conditions in parallel, movie/word sharded over the GPUs) -> finalize (sharded conditions) -> compare -> report.
# Per-episode resumable: re-submit the same wrapper after a timeout; finished conditions are skipped.
set -euo pipefail
source /path/to/REPO_ROOT/stage3/scripts/stage3_env.sh
: "${TASK:?}" "${CONFIG:?}" "${WALL_LIMIT_S:?}"
case "$TASK" in
  circuit) BUNDLE=$BUNDLE_CIRCUIT; EVALUATOR=$EVALUATOR_CIRCUIT; EVALDIR=$EVALDIR_CIRCUIT ;;
  movie)   BUNDLE=$BUNDLE_MOVIE;   EVALUATOR=$EVALUATOR_MOVIE;   EVALDIR=$EVALDIR_MOVIE ;;
  word)    BUNDLE=$BUNDLE_WORD;    EVALUATOR=$EVALUATOR_WORD;    EVALDIR=$EVALDIR_WORD ;;
  *) echo "STOP: unknown TASK $TASK"; exit 2 ;;
esac
OUT=$("$PY" -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['output_dir'])" "$CONFIG")
CONDS=$("$PY" -c "import yaml,sys; print(' '.join(yaml.safe_load(open(sys.argv[1]))['conditions']))" "$CONFIG")
J=${SLURM_JOB_ID:-nojob}
cd "$BUNDLE"
mkdir -p "$OUT/logs"
echo "job $J on $(hostname) start $(date -u +%FT%TZ) task=$TASK config=$CONFIG out=$OUT python=$PY"
nvidia-smi -L || true
N_GPU=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU' || echo 0)
[ "$N_GPU" -ge 1 ] || { echo "STOP: no GPU visible"; exit 2; }
if [ -f "$OUT/overall_results.json" ]; then echo "$OUT already complete -> nothing to do"; exit 0; fi

echo "== 1. in-job preflight (CPU)"
TRACK=$("$PY" -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1])).get('track','N'))" "$CONFIG")
PRE=preflight_s3.py; [ "$TRACK" = "C" ] && PRE=preflight_c.py
echo "track=$TRACK preflight=$PRE"
"$PY" "$STAGE3/evaluation/$PRE" --task "$TASK" --config "$CONFIG" --skip-pytest --allow-partial-output --report "$OUT/logs/preflight_in_job_$J.md" > "$OUT/logs/preflight_in_job_$J.log" 2>&1 || { tail -n 5 "$OUT/logs/preflight_in_job_$J.log"; echo "STOP: preflight NOT READY"; exit 3; }
tail -n 3 "$OUT/logs/preflight_in_job_$J.log"

echo "== 2. smoke ($(grep -o 'rows_per_condition: *[0-9]*' "$CONFIG" | head -1) per condition, one GPU each)"
"$PY" "$STAGE3/evaluation/make_eval_tasks.py" --task "$TASK" --config "$CONFIG" --phase smoke --n-gpu "$N_GPU" --out "$OUT/logs/smoke_tasks_$J.json"
if [ "$(cat "$OUT/logs/smoke_tasks_$J.json")" = "[]" ]; then echo "every condition already has a smoke report -> skipped"; else "$PY" "$STAGE3/scripts/run_tasks.py" "$OUT/logs/smoke_tasks_$J.json"; fi
for c in $CONDS; do echo "$c: $(tail -n 1 "$OUT/logs/smoke_$c.log" 2>/dev/null | cut -c1-300)"; done

echo "== 3. runtime projection (warning only: the runs are per-episode resumable)"
SLURM_LIMIT=$(squeue -j "${SLURM_JOB_ID:-0}" -h -o %l 2>/dev/null | head -1)
LIMIT_S=$("$PY" -c "
import sys,re
s=sys.argv[1].strip(); d=0
if '-' in s: d,s=s.split('-',1); d=int(d)
p=[int(x) for x in s.split(':')] if s and s!='UNLIMITED' else []
while len(p)<3: p=[0]+p
print(d*86400+p[0]*3600+p[1]*60+p[2] if p!=[0,0,0] else int(sys.argv[2]))" "$SLURM_LIMIT" "$WALL_LIMIT_S")
echo "wall limit: $SLURM_LIMIT ($LIMIT_S s)"
"$PY" "$STAGE3/evaluation/make_eval_tasks.py" --task "$TASK" --config "$CONFIG" --project --n-gpu "$N_GPU" --elapsed-s "$SECONDS" --wall-limit-s "$LIMIT_S"

echo "== 4. full run"
"$PY" "$STAGE3/evaluation/make_eval_tasks.py" --task "$TASK" --config "$CONFIG" --phase full --n-gpu "$N_GPU" --out "$OUT/logs/full_tasks_$J.json"
"$PY" "$STAGE3/scripts/run_tasks.py" "$OUT/logs/full_tasks_$J.json"

echo "== 5. finalize"
for c in $CONDS; do
  if [ ! -f "$OUT/$c/metrics.json" ]; then
    if [ "$TASK" = circuit ]; then echo "STOP: $c has no metrics.json (the circuit full run writes it itself)"; exit 4; fi
    "$PY" "$EVALUATOR" --config "$CONFIG" --condition "$c" --mode finalize
  fi
done

echo "== 6. compare + report"
"$PY" "$EVALDIR/compare_multi_conditions.py" --config "$CONFIG"
"$PY" "$EVALDIR/report_multi_evaluation.py" --config "$CONFIG" > "$OUT/logs/report.log"
"$PY" -m pip list --format=freeze 2>/dev/null > "$OUT/environment.txt" || true
echo "STAGE3 EVAL COMPLETE task=$TASK $(date -u +%FT%TZ)"
