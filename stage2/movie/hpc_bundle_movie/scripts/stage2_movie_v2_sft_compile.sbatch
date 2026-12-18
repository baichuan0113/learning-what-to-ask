#!/bin/bash
#SBATCH --job-name=s2_movie_c2_sft_v2_compile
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
# Job M-C2 (v2 plan section 5): CPU-only compile of the v2 (belief-scratchpad) SFT datasets from the FROZEN v1 master
# traces -> v2 QC (scratchpad fidelity, scores consistency >= 0.95, leakage) for both variants -> token statistics with the
# 8B tokenizer (0 truncation at 6144) -> freeze movie_v2_sft -> ELBO+EIG v2 training preflight.  --gres=gpu:1 only because
# this cluster rejects jobs without a GPU request; CUDA_VISIBLE_DEVICES is emptied.
#   sbatch /path/to/REPO_ROOT/scripts/stage2_movie_v2_sft_compile.sbatch

set -euo pipefail
ENV=/path/to/conda/envs/mtp_circuit_train
export PATH="$ENV/bin:$PATH"
PYTHON="$ENV/bin/python"
BUNDLE=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie
D=$BUNDLE/data/movie_recommendation
TRACES=$D/master_traces
BANK=$D/episode_bank_main
SFT2=$D/sft/movie_sft_v2
SFT2A=$D/sft/movie_sft_v2a
TEACHERS=elbo_eig,elbo_random,elbo_unc,particle_bayes_eig
TRAIN_CFG=$BUNDLE/training/configs/elbo_eig_v2_llama31_8b_lora_seed0.yaml
D2_SCRIPT=/path/to/REPO_ROOT/scripts/stage2_movie_train_elbo_eig_v2_llama31_8b.sbatch
cd "$BUNDLE"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 MTP_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export CUDA_VISIBLE_DEVICES=""

echo "job $SLURM_JOB_ID on $(hostname) start $(date)  python=$PYTHON"
# 0. inputs: the v1 frozen set (traces, prompts, code) must verify; the v2 code must be the tested version
sha256sum --quiet -c data/movie_recommendation/frozen/movie_pre_job_d_v1_sha256.txt && echo "frozen movie_pre_job_d_v1: OK"
"$PYTHON" -m pytest tests/test_sft_v2.py -q -p no:cacheprovider 2>&1 | tail -2
if [ -f data/movie_recommendation/frozen/movie_v2_sft_sha256.txt ]; then echo "STOP: movie_v2_sft already frozen"; exit 3; fi

# 1. compile both variants (v2: belief every turn + scores; v2a: v1 questions + v2 final) from the frozen traces
"$PYTHON" compile_sft_dataset_v2.py --traces-dir "$TRACES" --out-dir "$SFT2" --variant v2 --teachers "$TEACHERS"
"$PYTHON" compile_sft_dataset_v2.py --traces-dir "$TRACES" --out-dir "$SFT2A" --variant v2a --teachers "$TEACHERS"

# 2. QC (hard): scratchpad fidelity, scores consistency, leakage, cross-teacher
"$PYTHON" validate_sft_dataset_v2.py --sft-dir "$SFT2" --traces-dir "$TRACES" --bank "$BANK" --teachers "$TEACHERS" --variant v2
"$PYTHON" validate_sft_dataset_v2.py --sft-dir "$SFT2A" --traces-dir "$TRACES" --bank "$BANK" --teachers "$TEACHERS" --variant v2a

# 3. token statistics with the 8B tokenizer (v2 report; 0 over 6144 is asserted again by the training preflight)
"$PYTHON" report_sft_dataset_v2.py --sft-dir "$SFT2" --teachers "$TEACHERS" --tokenizer meta-llama/Llama-3.1-8B-Instruct --max-seq-length 6144
"$PYTHON" report_sft_dataset_v2.py --sft-dir "$SFT2A" --teachers "$TEACHERS" --tokenizer meta-llama/Llama-3.1-8B-Instruct --max-seq-length 6144

# 4. freeze v2 (prompts_v2, v2 code, SFT files, QC) and verify
"$PYTHON" freeze_v2.py --sft-dirs data/movie_recommendation/sft/movie_sft_v2,data/movie_recommendation/sft/movie_sft_v2a
sha256sum --quiet -c data/movie_recommendation/frozen/movie_v2_sft_sha256.txt && echo "frozen movie_v2_sft: OK"

# 5. ELBO+EIG v2 training preflight (CPU: frozen coverage, recipe identity vs the v1 anchor, masking, 0 truncation at 6144)
"$PYTHON" training/validate_training_setup.py --config "$TRAIN_CFG" --slurm-script "$D2_SCRIPT" \
    --report "$BUNDLE/training/elbo_eig_v2_preflight_report.md"
grep -q "READY FOR SBATCH" "$BUNDLE/training/elbo_eig_v2_preflight_report.md" && echo "D2-1 preflight: READY"
echo "M-C2 COMPLETE $(date)"
