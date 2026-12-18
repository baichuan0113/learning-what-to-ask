#!/bin/bash
# Approved by the user 2026-11-10: MOVE (not delete) HF Trainer checkpoint folders of finished runs + the 6 failed partial rebuttal
# run dirs from home to $SCRATCH. adapter_final / metrics / reports stay in home. Everything is recoverable from the offload dir.
set -u
SRC=/path/to/REPO_ROOT
DST=/lustre/smuexa01/client/path/to/OFFLOAD_DIR/checkpoints_20261110
FAILED=/lustre/smuexa01/client/path/to/OFFLOAD_DIR/failed_partial_runs_20261110
echo "start $(date)"
# 1. the six failed partial rebuttal training dirs (whole dirs: config.yaml, environment.txt, logs, checkpoints)
for d in elbo_eig_qwen3_8b_lora_seed0 elbo_eig_v2_qwen3_8b_lora_seed0 elbo_eig_llama32_3b_lora_seed0 elbo_eig_v2_llama32_3b_lora_seed0 elbo_eig_llama31_8b_lora_seed1 elbo_eig_v2_llama31_8b_lora_seed1; do
  p=$SRC/stage2/circuit/hpc_bundle/outputs/stage2_circuit/$d
  if [ -d "$p" ]; then
    if [ -e "$p/adapter_final" ] || [ -e "$p/training_report.md" ]; then echo "SKIP $d: looks complete"; continue; fi
    mkdir -p "$FAILED" && mv "$p" "$FAILED/" && echo "moved partial run $d -> $FAILED/"
  fi
done
# 2. checkpoints/ folders of finished runs (stage2 bundles + stage3)
find $SRC/stage2/circuit/hpc_bundle/outputs $SRC/stage2/movie/hpc_bundle_movie/outputs $SRC/stage2/word/hpc_bundle_word/outputs $SRC/stage3 -type d -name checkpoints 2>/dev/null | sort | while read -r ck; do
  run=$(dirname "$ck")
  if [ ! -e "$run/adapter_final" ] && [ ! -e "$run/training_report.md" ] && [ ! -e "$run/metrics.json" ]; then echo "SKIP $ck: no adapter_final/report next to it (not a finished run)"; continue; fi
  rel=${run#$SRC/}
  mkdir -p "$DST/$rel" && mv "$ck" "$DST/$rel/" && echo "moved $rel/checkpoints ($(du -sh "$DST/$rel/checkpoints" | cut -f1))"
done
echo "end $(date)"; echo "home usage now: $(du -sh --exclude=.snapshot $HOME 2>/dev/null | cut -f1)"
