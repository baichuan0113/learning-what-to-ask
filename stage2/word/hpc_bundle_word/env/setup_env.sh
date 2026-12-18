#!/bin/bash
# Create the conda environment for the Stage-2 Word Guess bundle (login node; ~5 min; needs internet).
#   bash env/setup_env.sh [env name, default mtp_word]
# Afterwards set WORD_PYTHON in collab/cluster_config.sh to "$(conda info --base)/envs/<name>/bin/python".
set -euo pipefail
NAME="${1:-mtp_word}"
conda create -y -n "$NAME" python=3.10
PIP="$(conda info --base)/envs/$NAME/bin/pip"
"$PIP" install --upgrade pip
# torch 2.8.0 with CUDA 12.8 wheels (A100/H100; driver >= 525).  For another CUDA line pick the matching index at pytorch.org.
"$PIP" install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
"$PIP" install -r "$(dirname "$0")/requirements_stage2_word.txt"
echo "done. python: $(conda info --base)/envs/$NAME/bin/python"
"$(conda info --base)/envs/$NAME/bin/python" -c "import torch, transformers, peft; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__, 'peft', peft.__version__)"
