#!/bin/bash
#SBATCH --job-name=s3b_joint_smoke
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=1:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage3/eig_criterion_transfer/logs/%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage3/eig_criterion_transfer/logs/%x_%j.err
# Stage 3b option 1 smoke: 24 dialogues + 24 ranking examples per source, 1 epoch (6 updates), then the evaluator on 24 circuit-bank examples.
set -euo pipefail
source /path/to/REPO_ROOT/stage3/scripts/stage3_env.sh
cd /path/to/REPO_ROOT/stage3/eig_criterion_transfer
rm -rf outputs/smoke/joint_soft
"$PY" -m torch.distributed.run --standalone --nproc_per_node=2 training/train_joint.py --config configs/train/MW_to_C_joint_soft.yaml --max-train-rows 24 --epochs 1 --output-dir outputs/smoke/joint_soft 2>&1 | grep -vE "it/s|s/it|Warning|warn" | tail -25
"$PY" - <<'PY'
import json
m = json.load(open("outputs/smoke/joint_soft/metrics.json"))
print("train entries:", [{k: round(v, 3) for k, v in h.items() if k in ("loss", "dlg_a", "rank_a", "dlg_b", "rank_b")} for h in m["log_history"] if "loss" in h][:3])
print("final eval:", {k: round(v, 3) for k, v in m["final_eval"].items() if isinstance(v, float)})
PY
echo "STAGE3B JOINT SMOKE COMPLETE $(date -u +%FT%TZ)"
