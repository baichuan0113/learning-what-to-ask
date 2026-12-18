#!/usr/bin/env bash
# Stage 2 Circuit Decoding -- pre-Job-D pipeline driver (plan section 39, phases A-J).
# Runs on a COMPUTE node (submit via ../../../scripts/stage2_circuit_pre_job_d.sbatch).
# CPU only.  Stops at the first failing stage.  Everything is written under this bundle.
#
#   PYTHON=/path/to/python WORKERS=32 bash run_pre_job_d_pipeline.sh [phase_from]
#
# phase_from (optional): A B C D E F G H I J  -- start at that phase (earlier outputs must exist).
set -euo pipefail

BUNDLE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$BUNDLE"
export MTP_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHON="${PYTHON:-/path/to/conda/envs/mtp_circuit/bin/python}"
WORKERS="${WORKERS:-${SLURM_CPUS_PER_TASK:-8}}"
START="${1:-A}"
BANK="$BUNDLE/data/circuit_decoding/episode_bank_main"
OFFICIAL="$BUNDLE/data/circuit_decoding/official_test_manifest.json"
TRACES="$BUNDLE/data/circuit_decoding/master_traces"
SMOKE="$BUNDLE/data/circuit_decoding/master_traces_smoke"
SFT="$BUNDLE/data/circuit_decoding/sft/circuit_sft_v1"
FROZEN="$BUNDLE/data/circuit_decoding/frozen"
LOGS="$BUNDLE/logs"
mkdir -p "$LOGS"
TEACHERS="elbo_eig elbo_random exact_bayes_eig"

phase_ge() { [[ "$1" > "$START" || "$1" == "$START" ]]; }
banner() { echo; echo "=============== [$(date '+%F %T')] Phase $1 ==============="; }

echo "host=$(hostname) python=$PYTHON workers=$WORKERS start=$START"
"$PYTHON" -c "import sys,numpy,torch;print('python',sys.version.split()[0],'numpy',numpy.__version__,'torch',torch.__version__)"
if [[ -f "$FROZEN/circuit_pre_job_d_v1_manifest.json" && "$START" < "I" ]]; then
  echo "ERROR: frozen v1 already exists ($FROZEN). v1 must not be overwritten; use --version v2 manually."; exit 3
fi

# ---------------------------------------------------------------- A: verify bundle
if phase_ge A; then
  banner "A: bundle verification (tests + adapter smoke)"
  "$PYTHON" -m pytest tests -q -p no:cacheprovider 2>&1 | tee "$LOGS/pipeline_pytest.log"
  "$PYTHON" bank_adapter.py --bank "$BANK" --split train --n 3 --seed 0 2>&1 | tee "$LOGS/pipeline_adapter_smoke.log"
fi

# ---------------------------------------------------------------- B: MAP capture regression (part of tests)
if phase_ge B; then
  banner "B: Stage-1 MAP-capture regression"
  "$PYTHON" -m pytest tests/test_stage1_trace_capture_regression.py -q -p no:cacheprovider 2>&1 | tee "$LOGS/pipeline_regression.log"
fi

# ---------------------------------------------------------------- C: smoke traces (30 rows / teacher)
if phase_ge C; then
  banner "C: smoke traces (30 train rows per teacher)"
  for t in $TEACHERS; do
    "$PYTHON" generate_master_traces.py --bank "$BANK" --split train --teacher "$t" --replicate 0 \
      --workers "$WORKERS" --limit 30 --chunk-size 10 --out "$SMOKE/train/$t.jsonl"
  done 2>&1 | tee "$LOGS/pipeline_smoke_generate.log"
  "$PYTHON" validate_master_traces.py --traces-dir "$SMOKE" --bank "$BANK" --splits train --official "$OFFICIAL" \
      --limit 30 --out "$SMOKE/reports/master_trace_qc.json" 2>&1 | tee "$LOGS/pipeline_smoke_qc.log"
  "$PYTHON" report_master_traces.py --traces-dir "$SMOKE" --bank "$BANK" --splits train --official "$OFFICIAL" \
      --no-ordering-gate 2>&1 | tee "$LOGS/pipeline_smoke_report.log"
fi

# ---------------------------------------------------------------- D: full CPU master traces
if phase_ge D; then
  banner "D: full master traces (train + val, 3 teachers, replicate 0)"
  for split in train val; do
    for t in $TEACHERS; do
      "$PYTHON" generate_master_traces.py --bank "$BANK" --split "$split" --teacher "$t" --replicate 0 \
        --workers "$WORKERS" --chunk-size 64 --resume --out "$TRACES/$split/$t.jsonl"
    done
  done 2>&1 | tee "$LOGS/pipeline_generate.log"
fi

# ---------------------------------------------------------------- E: Master Trace QC + report
if phase_ge E; then
  banner "E: Master Trace QC + teacher report"
  "$PYTHON" validate_master_traces.py --traces-dir "$TRACES" --bank "$BANK" --splits train,val --official "$OFFICIAL" \
      2>&1 | tee "$LOGS/pipeline_trace_qc.log"
  "$PYTHON" report_master_traces.py --traces-dir "$TRACES" --bank "$BANK" --splits train,val --official "$OFFICIAL" \
      2>&1 | tee "$LOGS/pipeline_trace_report.log"
fi

# ---------------------------------------------------------------- F: prompt template (frozen, hashed)
if phase_ge F; then
  banner "F: frozen prompt template"
  "$PYTHON" -c "from sft_format import load_prompts; p=load_prompts(); print('instruction', p['instruction_sha256']); print('last_turn', p['last_turn_sha256']); print('template', p['template_sha256'])" \
      2>&1 | tee "$LOGS/pipeline_prompt_hash.log"
fi

# ---------------------------------------------------------------- G: compile SFT
if phase_ge G; then
  banner "G: compile SFT datasets (first 18 queries + MAP@18)"
  "$PYTHON" compile_sft_dataset.py --traces-dir "$TRACES" --out-dir "$SFT" 2>&1 | tee "$LOGS/pipeline_compile_sft.log"
fi

# ---------------------------------------------------------------- H: SFT QC + report
if phase_ge H; then
  banner "H: SFT QC + statistics report"
  "$PYTHON" validate_sft_dataset.py --sft-dir "$SFT" --traces-dir "$TRACES" --bank "$BANK" 2>&1 | tee "$LOGS/pipeline_sft_qc.log"
  "$PYTHON" report_sft_dataset.py --sft-dir "$SFT" --tokenizer Qwen/Qwen3-8B --tokenizer meta-llama/Llama-3.1-8B-Instruct \
      2>&1 | tee "$LOGS/pipeline_sft_report.log"
fi

# ---------------------------------------------------------------- I: freeze / hash
if phase_ge I; then
  banner "I: freeze v1 manifest + sha256"
  "$PYTHON" freeze_pre_job_d.py --root "$BUNDLE" --bank "$BANK" --official "$OFFICIAL" --traces-dir "$TRACES" \
      --sft-dir "$SFT" --frozen-dir "$FROZEN" --version v1 2>&1 | tee "$LOGS/pipeline_freeze.log"
  (cd "$BUNDLE" && sha256sum --quiet -c "$FROZEN/circuit_pre_job_d_v1_sha256.txt") && echo "sha256sum -c: OK"
fi

# ---------------------------------------------------------------- J: readiness report
if phase_ge J; then
  banner "J: readiness report"
  "$PYTHON" pre_job_d_report.py --traces-dir "$TRACES" --sft-dir "$SFT" \
      --frozen-manifest "$FROZEN/circuit_pre_job_d_v1_manifest.json" --pytest-log "$LOGS/pipeline_pytest.log" \
      --out "$BUNDLE/docs/stage2_circuit_pre_job_d_report.md" 2>&1 | tee "$LOGS/pipeline_readiness.log"
fi

echo; echo "=============== [$(date '+%F %T')] pipeline finished: STOP (no Job D) ==============="
