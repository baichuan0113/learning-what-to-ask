#!/bin/bash
# Generic body of a Stage-3 training job (stage3 plan rev 2, sections 7-8): RUN and CONFIG are exported by the sbatch wrapper.
# Phases: in-job preflight (CPU) -> torchrun on 2 GPUs (train_stage3.py) -> post-training checks (GPU 0) -> report -> adapter hash.
set -euo pipefail
source /path/to/REPO_ROOT/stage3/scripts/stage3_env.sh
: "${RUN:?}" "${CONFIG:?}"
cd "$STAGE3"
J=${SLURM_JOB_ID:-nojob}
OUT=$("$PY" -c "import yaml,sys,os; d=yaml.safe_load(open(sys.argv[1]))['output_dir']; print(d if os.path.isabs(d) else os.path.join('$STAGE3', d))" "$CONFIG")
mkdir -p logs "$OUT"
echo "job $J on $(hostname) start $(date -u +%FT%TZ) run=$RUN config=$CONFIG out=$OUT python=$PY"
nvidia-smi -L || true
"$PY" - <<'PY'
import torch
assert torch.cuda.is_available() and torch.cuda.device_count() == 2, torch.cuda.device_count()
print("torch", torch.__version__, "gpus", torch.cuda.device_count())
PY
if [ -f "$OUT/training_report.md" ] && grep -q "TRAINING COMPLETE" "$OUT/training_report.md"; then echo "$OUT already complete"; exit 0; fi
echo "== 1. in-job training preflight (CPU)"
"$PY" training/validate_training_setup.py --config "$CONFIG" --skip-pytest --report "logs/train_preflight_${RUN}_$J.md" > "logs/train_preflight_${RUN}_$J.log" 2>&1 \
  || { tail -n 5 "logs/train_preflight_${RUN}_$J.log"; echo "STOP: training preflight NOT READY"; exit 3; }
tail -n 3 "logs/train_preflight_${RUN}_$J.log"
echo "== 2. training (2 GPUs)"
"$PY" -m torch.distributed.run --standalone --nproc_per_node=2 training/train_stage3.py --config "$CONFIG"
echo "== 3. post-training checks (GPU 0)"
CUDA_VISIBLE_DEVICES=0 "$PY" training/post_train_checks.py --config "$CONFIG"
echo "== 4. report + adapter hash"
"$PY" training/write_training_report.py --config "$CONFIG"
sha256sum "$OUT/adapter_final/adapter_model.safetensors" "$OUT/adapter_final/adapter_config.json" > "$OUT/adapter_final_sha256.txt"
grep -q "TRAINING COMPLETE" "$OUT/training_report.md"
echo "STAGE3 TRAIN COMPLETE run=$RUN $(date -u +%FT%TZ)"
