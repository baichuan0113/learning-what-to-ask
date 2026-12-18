#!/bin/bash
#SBATCH --job-name=s2_movie_d_elbo_random_v2_finalize
#SBATCH --partition=batch
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/logs/slurm_%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/logs/slurm_%x_%j.err
# Recovery of M-D2 elbo_random_v2 (Slurm 529285 died in Trainer._load_best_model after epoch 3): adapter_final/metrics.json were
# rebuilt on the login node from checkpoint-675 by training/finalize_from_checkpoint.py; this job runs the GPU post-training
# smoke test, the report and the adapter hash so the gate-2 preflight sees TRAINING COMPLETE + format smoke 8/8/8.
set -euo pipefail
ENV=/path/to/conda/envs/mtp_circuit_train
export PATH="$ENV/bin:$PATH"; PYTHON="$ENV/bin/python"
BUNDLE=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie
CONFIG=$BUNDLE/training/configs/elbo_random_v2_llama31_8b_lora_seed0.yaml
OUT=$BUNDLE/outputs/stage2_movie/elbo_random_v2_llama31_8b_lora_seed0
cd "$BUNDLE"
export MTP_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0
echo "job $SLURM_JOB_ID on $(hostname) start $(date)"
sha256sum --quiet -c data/movie_recommendation/frozen/movie_v2_sft_sha256.txt && echo "frozen v2 sft: OK"
[ -f "$OUT/adapter_final/adapter_model.safetensors" ] && [ -f "$OUT/metrics.json" ] || { echo "STOP: run finalize_from_checkpoint.py first"; exit 2; }
CUDA_VISIBLE_DEVICES=0 "$PYTHON" training/post_train_checks.py --config "$CONFIG"
"$PYTHON" training/write_training_report.py --config "$CONFIG"
sha256sum "$OUT/adapter_final/adapter_model.safetensors" "$OUT/adapter_final/adapter_config.json" > "$OUT/adapter_final_sha256.txt"
grep -q "TRAINING COMPLETE" "$OUT/training_report.md" && grep "format smoke-test" "$OUT/training_report.md"
echo "end $(date)"
