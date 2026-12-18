#!/bin/bash
#SBATCH --job-name=s3b_overfit_smoke
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=1:30:00
#SBATCH --output=/path/to/REPO_ROOT/stage3/eig_criterion_transfer/logs/%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage3/eig_criterion_transfer/logs/%x_%j.err
# Stage 3b pipeline check: can the ranker overfit 32 movie + 32 word examples (20 epochs, soft and hard)?  Then Top-1 on those same
# 32 movie training examples (movie has no low-contrast rows, so the first 32 rows of the file are exactly the trained ones).
set -euo pipefail
source /path/to/REPO_ROOT/stage3/scripts/stage3_env.sh
cd /path/to/REPO_ROOT/stage3/eig_criterion_transfer
echo "job ${SLURM_JOB_ID:-nojob} on $(hostname) start $(date -u +%FT%TZ)"
for cond in soft hard; do
  rm -rf outputs/smoke/overfit_$cond
  "$PY" -m torch.distributed.run --standalone --nproc_per_node=2 training/train_ranker.py --config configs/train/MW_to_C_$cond.yaml --max-train-rows 32 --epochs 20 --output-dir outputs/smoke/overfit_$cond 2>&1 | grep -E "^\{'loss'|eval_a|saved" | cut -c1-200
done
"$PY" - <<'PY'
import yaml
cfg = yaml.safe_load(open("configs/eval/circuit_pilot.yaml"))
cfg["experiment_name"] = "stage3b_overfit_smoke"
cfg["banks"] = {"movie_train32": {"path": "data/source/movie/train.jsonl", "task": "movie", "primary": True}, "word_val": {"path": "data/source/word/val.jsonl", "task": "word"}}
cfg["conditions"] = {"base": {"adapter": None, "display": "Base"}, "overfit_soft": {"adapter": "outputs/smoke/overfit_soft/adapter_final", "display": "overfit soft (32 ex, 20 ep)"},
                     "overfit_hard": {"adapter": "outputs/smoke/overfit_hard/adapter_final", "display": "overfit hard (32 ex, 20 ep)"}}
cfg["contrasts"] = [["overfit_soft", "base"], ["overfit_hard", "base"]]; cfg["variants"] = ["none"]; cfg["variant_conditions"] = []
cfg["output_dir"] = "outputs/smoke/overfit_eval"
yaml.safe_dump(cfg, open("configs/eval/overfit_smoke.yaml", "w"), sort_keys=False)
PY
rm -rf outputs/smoke/overfit_eval
CUDA_VISIBLE_DEVICES=0 "$PY" evaluation/evaluate_ranker.py --config configs/eval/overfit_smoke.yaml --limit 32 2>&1 | grep -E "^\s+\[|^\|" | cut -c1-200
echo "STAGE3B OVERFIT SMOKE COMPLETE $(date -u +%FT%TZ)"
