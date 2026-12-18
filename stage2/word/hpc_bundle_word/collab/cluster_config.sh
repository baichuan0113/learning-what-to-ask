# Cluster-specific settings for the two collaborator jobs (sourced by collab/job1_*.sbatch and collab/job2_*.sbatch).
# EDIT THESE (or export them before sbatch; a file collab/cluster_config.local.sh, if present, overrides this one).

# 1. Python of the conda environment created by env/setup_env.sh (absolute path recommended)
export WORD_PYTHON="${WORD_PYTHON:-python}"

# 2. Base model: a LOCAL DIRECTORY holding meta-llama/Llama-3.1-8B-Instruct (config.json, tokenizer, *.safetensors),
#    e.g. the output of collab/download_model.sh, or the HF id if it is already in this machine's HF cache ($HF_HOME).
export MTP_BASE_MODEL="${MTP_BASE_MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

# 3. CPU workers for the teacher rollouts (W-A); default = the job's CPUs
export WORD_CPU_WORKERS="${WORD_CPU_WORKERS:-${SLURM_CPUS_PER_TASK:-8}}"

# 4. Nothing below needs editing: the jobs run offline (no downloads) with deterministic settings
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 MTP_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
# less allocator fragmentation: a movie v2 run died at the end when rank 1 loaded the best adapter onto a full GPU 0 (PEFT/safetensors quirk)
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
