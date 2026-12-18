#!/bin/bash
#SBATCH --job-name=stage3_c_prelim_circuit100
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=5:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage3/logs/%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage3/logs/%x_%j.err
# Stage 3 TRACK C PRELIMINARY held-out result (user request 2026-09-16): the S3A-c student (movie + word -> circuit, canonical envelope)
# and the base on the first 100 official circuit rows under protocol c, written into the FINAL Track C circuit output dir (resumable:
# stage3_c_circuit.sbatch continues from these rows and adds the S3B-c / S3C-c source checks).  Then a paired table on rows 0-99 against
# the Track N S3A student (s3), the P0 base / single-source students (s3) and the Stage-2 in-domain student (v1), same rows.
#   sbatch --dependency=afterok:<S3A_c training job> /path/to/REPO_ROOT/stage3/scripts/stage3_c_prelim_circuit100.sbatch
set -euo pipefail
source /path/to/REPO_ROOT/stage3/scripts/stage3_env.sh
CONFIG=$STAGE3/evaluation/configs/c_circuit_official300.yaml
OUT=$STAGE3/outputs/c_circuit_official300_seed0
P0=$STAGE3/outputs/p0_circuit_official300_seed0
S3A_N=$STAGE3/outputs/s3a_heldout_circuit_official300_seed0
INDOM=$STAGE2/circuit/hpc_bundle/outputs/stage2_circuit/eval_official300_4cond_seed0
N=100
J=${SLURM_JOB_ID:-nojob}
cd "$BUNDLE_CIRCUIT"
mkdir -p "$OUT/logs"
echo "job $J on $(hostname) start $(date -u +%FT%TZ)"
nvidia-smi -L || true
echo "== 1. preflight (Track C; the S3A-c adapter must exist; the S3B-c / S3C-c adapters may still be training)"
"$PY" "$STAGE3/evaluation/preflight_c.py" --task circuit --config "$CONFIG" --skip-pytest --allow-partial-output --allow-partial-smoke --allow-missing-adapters --report "$OUT/logs/preflight_prelim_$J.md" > "$OUT/logs/preflight_prelim_$J.log" 2>&1 || { tail -n 5 "$OUT/logs/preflight_prelim_$J.log"; echo "STOP: preflight NOT READY"; exit 3; }
tail -n 3 "$OUT/logs/preflight_prelim_$J.log"
[ -f "$STAGE3/outputs/train_S3A_c_movie_word_to_circuit_seed0/adapter_final/adapter_model.safetensors" ] || { echo "STOP: S3A-c adapter missing"; exit 3; }
echo "== 2. smoke (4 rows) of base + s3a_c_student, one GPU each"
"$PY" - "$OUT" "$CONFIG" "$J" <<'PY'
import json, os, sys
out, cfg, j = sys.argv[1:4]
py = os.environ["PY"]; ev = os.environ["EVALUATOR_CIRCUIT"]
tasks = [{"name": f"smoke:{c}", "cmd": f"{py} {ev} --config {cfg} --condition {c} --mode smoke", "gpus": 1, "log": f"{out}/logs/smoke_{c}.log"}
         for c in ("base", "s3a_c_student") if not os.path.exists(f"{out}/smoke/{c}/smoke_report.json")]
json.dump(tasks, open(f"{out}/logs/prelim_smoke_tasks_{j}.json", "w"), indent=1)
print("smoke tasks:", [t["name"] for t in tasks])
PY
"$PY" "$STAGE3/scripts/run_tasks.py" "$OUT/logs/prelim_smoke_tasks_$J.json" || { echo "smoke FAILED"; exit 2; }
for c in base s3a_c_student; do echo "$c: $(tail -n 1 "$OUT/logs/smoke_$c.log" | cut -c1-300)"; done
echo "== 3. first $N official rows of base + s3a_c_student (full mode, --limit; the evaluator's final 300-row assertion is expected to fail)"
"$PY" - "$OUT" "$CONFIG" "$J" "$N" <<'PY'
import json, os, sys
out, cfg, j, n = sys.argv[1:5]
py = os.environ["PY"]; ev = os.environ["EVALUATOR_CIRCUIT"]
tasks = [{"name": f"prelim:{c}", "cmd": f"{py} {ev} --config {cfg} --condition {c} --mode full --limit {n}; true", "gpus": 1, "log": f"{out}/logs/prelim_full_{c}_limit{n}.log"}
         for c in ("base", "s3a_c_student")]
json.dump(tasks, open(f"{out}/logs/prelim_full_tasks_{j}.json", "w"), indent=1)
PY
"$PY" "$STAGE3/scripts/run_tasks.py" "$OUT/logs/prelim_full_tasks_$J.json" || true
for c in base s3a_c_student; do n=$(ls "$OUT/$c/episodes" 2>/dev/null | wc -l); echo "$c: $n episode files"; [ "$n" -ge "$N" ] || { echo "STOP: only $n rows for $c"; tail -n 5 "$OUT/logs/prelim_full_${c}_limit$N.log"; exit 4; }; done
echo "== 4. preliminary table on rows 0-$((N-1)) (Track C base + S3A-c; Track N S3A (s3), P0 base / single-source students (s3), Stage-2 in-domain (v1) on the same rows)"
"$PY" "$STAGE3/evaluation/prelim_table.py" --task circuit --rows $N --base "$OUT:base" --cond "$OUT:s3a_c_student" --cond "$S3A_N:s3a_student" --cond "$P0:base" \
  --cond "$P0:movie_elbo_eig_v2_student" --cond "$P0:word_elbo_eig_v2_student" --cond "$INDOM:elbo_eig_student" \
  --label "base=Base (Track C: c protocol, canonical prompt)" --label "s3a_c_student=S3A-c movie+word student (Track C)" --label "s3a_student=S3A movie+word student (Track N, s3)" \
  --label "movie_elbo_eig_v2_student=P0 movie student (s3)" --label "word_elbo_eig_v2_student=P0 word student (s3)" --label "elbo_eig_student=Stage-2 in-domain ELBO+EIG (v1)" \
  --title "PRELIMINARY TRACK C held-out circuit result, official rows 0-$((N-1)) (paired vs the Track C base; the P0 base row is the Track N base under s3)" \
  --out "$STAGE3/docs/c_prelim_circuit$N.md" --json "$STAGE3/docs/c_prelim_circuit$N.json"
echo "STAGE3 C PRELIM COMPLETE $(date -u +%FT%TZ)"
