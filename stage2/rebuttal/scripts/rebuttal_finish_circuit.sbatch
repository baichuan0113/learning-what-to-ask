#!/bin/bash
#SBATCH --job-name=reb_finish_circuit
#SBATCH --partition=short
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/path/to/REPO_ROOT/stage2/rebuttal/logs/slurm_%x_%j.out
#SBATCH --error=/path/to/REPO_ROOT/stage2/rebuttal/logs/slurm_%x_%j.err
# Step 5 of rebuttal_eval_circuit.sbatch (within-run paired comparisons + report) for an evaluation whose conditions are all
# finalized.  Needed once (2026-11-10): the three stride-3 circuit evaluations finished every condition but compare_multi_conditions.py
# rejected the non-contiguous row ids; fixed there, this job re-runs the CPU-only tail.   CFG=<eval config, relative to the bundle>
set -uo pipefail
: "${CFG:?CFG=<evaluation config, relative to the bundle>}"
ENV=/path/to/conda/envs/mtp_circuit_train
PYTHON="$ENV/bin/python"
BUNDLE=/path/to/REPO_ROOT/stage2/circuit/hpc_bundle
cd "$BUNDLE"
CONFIG="$BUNDLE/$CFG"
OUT="$BUNDLE/$("$PYTHON" -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['output_dir'])" "$CONFIG")"
N_ROWS=$("$PYTHON" -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['expected_rows'])" "$CONFIG")
CONDS=$("$PYTHON" -c "import yaml,sys; print(' '.join(yaml.safe_load(open(sys.argv[1]))['conditions']))" "$CONFIG")
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 MTP_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0
echo "job $SLURM_JOB_ID on $(hostname) start $(date) config=$CFG rows=$N_ROWS conds=[$CONDS] out=$OUT"
for c in $CONDS; do
  [ -f "$OUT/$c/metrics.json" ] || { echo "STOP: $c not finalized"; exit 4; }
  n=$(wc -l < "$OUT/$c/trajectories.jsonl"); echo "$c: $n rows"; [ "$n" -eq "$N_ROWS" ] || { echo "STOP: $c has $n rows"; exit 4; }
done
echo "== 5. within-run paired comparisons + report"
"$PYTHON" evaluation/official_v2/compare_multi_conditions.py --config "$CONFIG" || { echo "COMPARE FAILED"; exit 1; }
"$PYTHON" evaluation/official_v2/report_multi_evaluation.py --config "$CONFIG" || echo "(report script failed; results_table.md / overall_results.json are complete)"
"$PYTHON" -m pip list --format=freeze 2>/dev/null > "$OUT/environment.txt" || true
echo "REBUTTAL CIRCUIT EVAL COMPLETE $(basename $CFG .yaml) $(date)"
