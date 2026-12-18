#!/usr/bin/env bash
# Stage 2 Movie Recommendation -- pre-Job-D pipeline driver (Job M-A, plan section 20, phases A-K).
# Runs on a COMPUTE node (submitted via scripts/stage2_movie_pre_job_d.sbatch).  CPU only.
# Stops at the first failing stage.  Everything is written under this bundle.
#
#   PYTHON=/path/to/python WORKERS=32 bash run_pre_job_d_pipeline.sh [phase_from]
#
# phase_from (optional): A B C D E F G H I J K -- start at that phase (earlier outputs must exist).
set -euo pipefail

BUNDLE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$BUNDLE"
export MTP_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PYTHON="${PYTHON:-/path/to/conda/envs/mtp_circuit/bin/python}"
WORKERS="${WORKERS:-${SLURM_CPUS_PER_TASK:-8}}"
START="${1:-A}"
D="$BUNDLE/data/movie_recommendation"
BANK="$D/episode_bank_main"
OFFICIAL="$D/official_test_manifest.json"
TRACES="$D/master_traces"
SMOKE="$D/master_traces_smoke"
SFT="$D/sft/movie_sft_v1"
FROZEN="$D/frozen"
REF="$D/teacher_reference"
LOGS="$BUNDLE/logs"
mkdir -p "$LOGS"

phase_ge() { [[ "$1" > "$START" || "$1" == "$START" ]]; }
banner() { echo; echo "=============== [$(date '+%F %T')] Phase $1 ==============="; }

echo "host=$(hostname) python=$PYTHON workers=$WORKERS start=$START"
"$PYTHON" -c "import sys,numpy,torch;print('python',sys.version.split()[0],'numpy',numpy.__version__,'torch',torch.__version__)"
if [[ -f "$FROZEN/movie_pre_job_d_v1_manifest.json" && "$START" < "J" ]]; then
  echo "ERROR: frozen v1 already exists ($FROZEN). v1 must not be overwritten; use --version v2 manually."; exit 3
fi

# ---------------------------------------------------------------- A: tests
if phase_ge A; then
  banner "A: bundle verification (pytest)"
  "$PYTHON" -m pytest tests -q -p no:cacheprovider 2>&1 | tee "$LOGS/pipeline_pytest.log"
fi

# ---------------------------------------------------------------- B: main bank
if phase_ge B; then
  banner "B: generate episode_bank_main (220 sets x 20 users), validate, official-comparison report"
  if [[ -f "$BANK/bank_manifest.json" ]]; then echo "ERROR: $BANK already exists (frozen input); remove it manually or restart from C"; exit 3; fi
  "$PYTHON" generate_episode_bank.py --preset main --out-dir "$BANK" 2>&1 | tee "$LOGS/pipeline_bank.log"
fi

# ---------------------------------------------------------------- C: Stage-1 regression + Stage-2 teacher reference (official rows)
if phase_ge C; then
  banner "C: Stage-1 regression (Bradley-Terry replay + 10-turn top-1) and deterministic reference on the official 1000 rows"
  "$PYTHON" stage1_regression.py --workers "$WORKERS" --k-exact 50 --out-dir "$REF" 2>&1 | tee "$LOGS/pipeline_regression.log"
fi

# ---------------------------------------------------------------- D: smoke traces
if phase_ge D; then
  banner "D: smoke traces (debug bank, 10 train rows, 4 teachers) + QC + report"
  "$PYTHON" generate_master_traces.py --bank "$D/episode_bank_debug" --split train --workers "$WORKERS" --limit 10 \
      --chunk-size 5 --traces-dir "$SMOKE" 2>&1 | tee "$LOGS/pipeline_smoke_generate.log"
  "$PYTHON" validate_master_traces.py --traces-dir "$SMOKE" --bank "$D/episode_bank_debug" --splits train --limit 10 \
      --out "$SMOKE/reports/master_trace_qc.json" 2>&1 | tee "$LOGS/pipeline_smoke_qc.log"
  "$PYTHON" report_master_traces.py --traces-dir "$SMOKE" --bank "$D/episode_bank_debug" --splits train --no-ordering-gate \
      2>&1 | tee "$LOGS/pipeline_smoke_report.log"
fi

# ---------------------------------------------------------------- E: full traces
if phase_ge E; then
  banner "E: full master traces (train + val + synthetic_test, 4 teachers, replicate 0, deterministic user)"
  for split in train val synthetic_test; do
    "$PYTHON" generate_master_traces.py --bank "$BANK" --split "$split" --workers "$WORKERS" --chunk-size 32 --resume \
        --traces-dir "$TRACES"
  done 2>&1 | tee "$LOGS/pipeline_generate.log"
fi

# ---------------------------------------------------------------- F: QC + report
if phase_ge F; then
  banner "F: Master Trace QC + teacher report"
  "$PYTHON" validate_master_traces.py --traces-dir "$TRACES" --bank "$BANK" --splits train,val,synthetic_test 2>&1 | tee "$LOGS/pipeline_trace_qc.log"
  "$PYTHON" report_master_traces.py --traces-dir "$TRACES" --bank "$BANK" --splits train,val,synthetic_test 2>&1 | tee "$LOGS/pipeline_trace_report.log"
fi

# ---------------------------------------------------------------- G: prompt hash
if phase_ge G; then
  banner "G: frozen prompt template"
  "$PYTHON" -c "from sft_format import load_prompts; p=load_prompts(); print('instruction', p['instruction_sha256']); print('last_turn', p['last_turn_sha256']); print('template', p['template_sha256'])" \
      2>&1 | tee "$LOGS/pipeline_prompt_hash.log"
fi

# ---------------------------------------------------------------- H: compile SFT
if phase_ge H; then
  banner "H: compile SFT datasets (10 questions + teacher recommendation)"
  "$PYTHON" compile_sft_dataset.py --traces-dir "$TRACES" --out-dir "$SFT" 2>&1 | tee "$LOGS/pipeline_compile_sft.log"
fi

# ---------------------------------------------------------------- I: SFT QC + report
if phase_ge I; then
  banner "I: SFT QC + statistics report (Llama-3.1 tokenizer, local)"
  "$PYTHON" validate_sft_dataset.py --sft-dir "$SFT" --traces-dir "$TRACES" --bank "$BANK" 2>&1 | tee "$LOGS/pipeline_sft_qc.log"
  "$PYTHON" report_sft_dataset.py --sft-dir "$SFT" --traces-dir "$TRACES" --tokenizer meta-llama/Llama-3.1-8B-Instruct \
      2>&1 | tee "$LOGS/pipeline_sft_report.log"
fi

# ---------------------------------------------------------------- J: freeze
if phase_ge J; then
  banner "J: freeze v1 manifest + sha256"
  "$PYTHON" freeze_pre_job_d.py --root "$BUNDLE" --bank "$BANK" --official "$OFFICIAL" --traces-dir "$TRACES" \
      --sft-dir "$SFT" --frozen-dir "$FROZEN" --teacher-reference-dir "$REF" --version v1 2>&1 | tee "$LOGS/pipeline_freeze.log"
  (cd "$BUNDLE" && sha256sum --quiet -c "$FROZEN/movie_pre_job_d_v1_sha256.txt") && echo "sha256sum -c: OK"
fi

# ---------------------------------------------------------------- K: readiness report
if phase_ge K; then
  banner "K: readiness report"
  "$PYTHON" pre_job_d_report.py --bank "$BANK" --traces-dir "$TRACES" --sft-dir "$SFT" --ref-dir "$REF" \
      --frozen-manifest "$FROZEN/movie_pre_job_d_v1_manifest.json" --pytest-log "$LOGS/pipeline_pytest.log" \
      --out "$BUNDLE/docs/stage2_movie_pre_job_d_report.md" 2>&1 | tee "$LOGS/pipeline_readiness.log"
fi

echo; echo "=============== [$(date '+%F %T')] pipeline finished: STOP (no Job D) ==============="
