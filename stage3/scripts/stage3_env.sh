# Common environment of every Stage-3 job (sourced by the sbatch scripts; SMU SuperPOD, conda env mtp_circuit_train).
export PY=/path/to/conda/envs/mtp_circuit_train/bin/python
export STAGE3=/path/to/REPO_ROOT/stage3
export STAGE2=/path/to/REPO_ROOT/stage2
export BUNDLE_CIRCUIT=$STAGE2/circuit/hpc_bundle
export BUNDLE_MOVIE=$STAGE2/movie/hpc_bundle_movie
export BUNDLE_WORD=$STAGE2/word/hpc_bundle_word
export EVALUATOR_CIRCUIT=evaluation/evaluate_official_circuit.py
export EVALUATOR_MOVIE=evaluation/official_v2/evaluate_official_movie.py
export EVALUATOR_WORD=evaluation/official/evaluate_official_word.py
export EVALDIR_CIRCUIT=evaluation
export EVALDIR_MOVIE=evaluation/official_v2
export EVALDIR_WORD=evaluation/official
export MTP_BASE_MODEL=meta-llama/Llama-3.1-8B-Instruct
export WORD_PYTHON=$PY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 MTP_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PATH=$(dirname $PY):$PATH
