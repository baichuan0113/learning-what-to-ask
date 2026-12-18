#!/bin/bash
#SBATCH --job-name=stage3_s3a_prelim_circuit100
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage3/logs/%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage3/logs/%x_%j.err
# Stage 3 PRELIMINARY held-out result (user request 2026-09-16): the S3A student (movie + word -> circuit) on the first 100 official
# circuit rows under the s3 protocol, written into the FINAL held-out output dir (resumable: the later 300-row job continues from these
# rows).  Then a paired table against the base and the P0 single-source students on the same rows 0-99 (from the P0 output dir).
#   sbatch --dependency=afterok:<S3A training job> /path/to/REPO_ROOT/stage3/scripts/stage3_s3a_prelim_circuit100.sbatch
set -euo pipefail
source /path/to/REPO_ROOT/stage3/scripts/stage3_env.sh
CONFIG=$STAGE3/evaluation/configs/s3a_heldout_circuit_official300.yaml
OUT=$STAGE3/outputs/s3a_heldout_circuit_official300_seed0
P0=$STAGE3/outputs/p0_circuit_official300_seed0
N=100
J=${SLURM_JOB_ID:-nojob}
cd "$BUNDLE_CIRCUIT"
mkdir -p "$OUT/logs"
echo "job $J on $(hostname) start $(date -u +%FT%TZ)"
nvidia-smi -L || true
echo "== 1. preflight (adapter of run S3A must exist)"
"$PY" "$STAGE3/evaluation/preflight_s3.py" --task circuit --config "$CONFIG" --skip-pytest --allow-partial-output --allow-partial-smoke --report "$OUT/logs/preflight_prelim_$J.md" > "$OUT/logs/preflight_prelim_$J.log" 2>&1 || { tail -n 5 "$OUT/logs/preflight_prelim_$J.log"; echo "STOP: preflight NOT READY"; exit 3; }
tail -n 3 "$OUT/logs/preflight_prelim_$J.log"
echo "== 2. smoke (4 rows) of the S3A student"
[ -d "$OUT/smoke/s3a_student" ] || CUDA_VISIBLE_DEVICES=0 "$PY" $EVALUATOR_CIRCUIT --config "$CONFIG" --condition s3a_student --mode smoke > "$OUT/logs/smoke_s3a_student.log" 2>&1 || { tail -n 3 "$OUT/logs/smoke_s3a_student.log"; echo "smoke FAILED"; exit 2; }
tail -n 1 "$OUT/logs/smoke_s3a_student.log" | cut -c1-200
echo "== 3. first $N official rows of the S3A student (full mode, --limit; the evaluator's final 300-row assertion is expected to fail)"
CUDA_VISIBLE_DEVICES=0 "$PY" $EVALUATOR_CIRCUIT --config "$CONFIG" --condition s3a_student --mode full --limit $N > "$OUT/logs/full_s3a_student_limit$N.log" 2>&1 || true
n=$(ls "$OUT/s3a_student/episodes" 2>/dev/null | wc -l); echo "s3a_student: $n episode files"; [ "$n" -ge "$N" ] || { echo "STOP: only $n rows"; tail -n 5 "$OUT/logs/full_s3a_student_limit$N.log"; exit 4; }
echo "== 4. preliminary table on rows 0-$((N-1)) (base + P0 single-source students from the P0 dir; missing rows are reported, not invented)"
"$PY" "$STAGE3/evaluation/prelim_table.py" --task circuit --rows $N --base "$P0:base" --cond "$OUT:s3a_student" --cond "$P0:movie_elbo_eig_v2_student" --cond "$P0:word_elbo_eig_v2_student" \
  --label "base=Base (s3)" --label "s3a_student=S3A movie+word student" --label "movie_elbo_eig_v2_student=P0 movie student" --label "word_elbo_eig_v2_student=P0 word student" \
  --title "PRELIMINARY S3A held-out circuit result, official rows 0-$((N-1))" --out "$STAGE3/docs/s3a_prelim_circuit$N.md" --json "$STAGE3/docs/s3a_prelim_circuit$N.json"
echo "STAGE3 S3A PRELIM COMPLETE $(date -u +%FT%TZ)"
