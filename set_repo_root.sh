#!/usr/bin/env bash
# Fill in the placeholders left in the scripts, configs and docs when the code was published.
#
#   bash set_repo_root.sh                                   # /path/to/REPO_ROOT -> this directory
#   bash set_repo_root.sh --conda /opt/conda                # also /path/to/conda -> /opt/conda
#   bash set_repo_root.sh --account my_account              # also YOUR_SLURM_ACCOUNT -> my_account
#   bash set_repo_root.sh --root /abs/path                  # use another root than this directory
#
# Only regular text files are edited (symlinks in scripts/ are left as links). Idempotent.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONDA=""; ACCOUNT=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --root) ROOT="$2"; shift 2 ;;
    --conda) CONDA="$2"; shift 2 ;;
    --account) ACCOUNT="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
cd "$ROOT"
expr=(-e "s#/path/to/REPO_ROOT#${ROOT}#g")
[[ -n "$CONDA" ]] && expr+=(-e "s#/path/to/conda#${CONDA}#g")
[[ -n "$ACCOUNT" ]] && expr+=(-e "s#YOUR_SLURM_ACCOUNT#${ACCOUNT}#g")
n=0
while IFS= read -r -d '' f; do
  if grep -qI -e "/path/to/REPO_ROOT" -e "/path/to/conda" -e "YOUR_SLURM_ACCOUNT" "$f"; then
    sed -i "${expr[@]}" "$f"; n=$((n+1))
  fi
done < <(find . -type f -not -path "./.git/*" -not -name "set_repo_root.sh" -print0)
echo "repo root set to ${ROOT} in ${n} files"
[[ -z "$CONDA" ]] && echo "note: /path/to/conda still needs your conda path (re-run with --conda /path)"
[[ -z "$ACCOUNT" ]] && echo "note: YOUR_SLURM_ACCOUNT still needs your account (re-run with --account name)"
exit 0
