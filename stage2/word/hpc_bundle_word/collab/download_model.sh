#!/bin/bash
# One-time download of the base model into the bundle (login node with internet; needs a Hugging Face token with access to
# meta-llama/Llama-3.1-8B-Instruct: https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct).  ~16 GB.
#   huggingface-cli login            (or export HF_TOKEN=...)
#   bash collab/download_model.sh    -> models/Llama-3.1-8B-Instruct ; then set MTP_BASE_MODEL to that directory in collab/cluster_config.sh
set -euo pipefail
BUNDLE="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${1:-$BUNDLE/models/Llama-3.1-8B-Instruct}"
mkdir -p "$DEST"
huggingface-cli download meta-llama/Llama-3.1-8B-Instruct --local-dir "$DEST" \
  --include "config.json" "generation_config.json" "tokenizer*" "special_tokens_map.json" "model.safetensors.index.json" "model-*.safetensors"
echo "downloaded to $DEST"
echo "now set in collab/cluster_config.sh:  export MTP_BASE_MODEL=\"$DEST\""
