#!/bin/bash
#SBATCH --job-name=s3b_smoke_gpu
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
# Stage 3b phase 5 training smoke: 64 examples per source (CW -> M, soft), 1 epoch on 2 GPUs, then the evaluator on the smoke bank and
# 40 examples of the circuit source val bank (base vs the smoke adapter): loss decreases, adapter loads, logits shape, no target rows read.
set -euo pipefail
source /path/to/REPO_ROOT/stage3/scripts/stage3_env.sh
cd /path/to/REPO_ROOT/stage3/eig_criterion_transfer
echo "job ${SLURM_JOB_ID:-nojob} on $(hostname) start $(date -u +%FT%TZ)"
if [ ! -f outputs/smoke/train_CW_to_M_soft/TRAINING_COMPLETE ]; then rm -rf outputs/smoke/train_CW_to_M_soft; "$PY" -m torch.distributed.run --standalone --nproc_per_node=2 training/train_ranker.py --config configs/train/CW_to_M_soft.yaml --max-train-rows 64 --epochs 1 --output-dir outputs/smoke/train_CW_to_M_soft; fi
"$PY" - <<'PY'
import json, yaml
m = json.load(open("outputs/smoke/train_CW_to_M_soft/metrics.json"))
hist = [h for h in m["log_history"] if "loss" in h]
print("train loss entries:", [round(h["loss"], 4) for h in hist], "train_loss:", m["train_result"].get("train_loss"), "| final eval:", {k: v for k, v in m["final_eval"].items() if "loss" in k or "top1" in k})
cfg = yaml.safe_load(open("configs/eval/circuit_pilot.yaml"))
cfg["banks"] = {"smoke_circuit": {"path": "data/eval/smoke/circuit_bank.jsonl", "task": "circuit", "primary": True}, "src_circuit_val": {"path": "data/source/circuit/val.jsonl", "task": "circuit"}}
cfg["conditions"] = {"base": {"adapter": None, "display": "Base"}, "soft_eig": {"adapter": "outputs/smoke/train_CW_to_M_soft/adapter_final", "display": "smoke soft"}}
cfg["contrasts"] = [["soft_eig", "base"]]; cfg["variants"] = ["none", "permuted", "no_history", "anon_payload"]; cfg["variant_conditions"] = ["soft_eig"]
cfg["output_dir"] = "outputs/smoke/eval"; cfg["experiment_name"] = "stage3b_smoke_eval"
yaml.safe_dump(cfg, open("configs/eval/smoke.yaml", "w"), sort_keys=False)
PY
rm -rf outputs/smoke/eval
CUDA_VISIBLE_DEVICES=0 "$PY" evaluation/evaluate_ranker.py --config configs/eval/smoke.yaml --limit 40
"$PY" evaluation/report.py --config configs/eval/smoke.yaml --out outputs/smoke/eval/report.md --title "Stage 3b GPU smoke" | tail -25
echo "STAGE3B SMOKE COMPLETE $(date -u +%FT%TZ)"
