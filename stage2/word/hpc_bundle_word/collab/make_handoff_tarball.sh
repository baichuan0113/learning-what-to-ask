#!/bin/bash
# Pack the bundle for the collaborator: code + frozen inputs + Stage-1 results, WITHOUT run outputs, logs, generated Stage-2 data,
# our cluster override, model weights or caches.  The collaborator's jobs regenerate everything from the frozen inputs.
#   bash collab/make_handoff_tarball.sh [dest dir, default: the parent of the bundle]
set -euo pipefail
BUNDLE="$(cd "$(dirname "$0")/.." && pwd)"
NAME="$(basename "$BUNDLE")"
DEST="${1:-$(dirname "$BUNDLE")}"
STAMP="$(date -u +%Y%m%dT%H%MZ)"
OUT="$DEST/word_stage2_bundle_${STAMP}.tar.gz"
tar -C "$(dirname "$BUNDLE")" -czf "$OUT" \
  --exclude="$NAME/outputs" --exclude="$NAME/logs" --exclude="$NAME/results_to_send" --exclude="$NAME/data/word_guess_stage2" \
  --exclude="$NAME/models" --exclude="$NAME/collab/cluster_config.local.sh" --exclude="__pycache__" --exclude="*.pyc" \
  --exclude="$NAME/training/*_preflight_report.*" --exclude="$NAME/evaluation/official/docs" \
  --exclude="$NAME/docs/stage2_word_pre_job_d_report.*" --exclude="$NAME/docs/stage2_word_stage1_regression.*" \
  --exclude="$NAME/docs/stage2_word_v2_compile_report.*" \
  "$NAME"
echo "hand-off tarball: $OUT ($(du -h "$OUT" | cut -f1))"
tar -tzf "$OUT" | head -3; echo "..."; tar -tzf "$OUT" | wc -l | xargs echo "files:"
