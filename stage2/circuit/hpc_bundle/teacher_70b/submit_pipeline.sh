#!/bin/bash
# Submit the strong-teacher pipeline as a Slurm dependency chain (70B plan section 34) and record every job id
# and exact command in teacher_70b/run_manifest.json.
#   bash teacher_70b/submit_pipeline.sh                # T70 -> S70 -> E70
#   bash teacher_70b/submit_pipeline.sh --from s70     # (re)submit S70 -> E70 only (T70 artifacts complete)
#   bash teacher_70b/submit_pipeline.sh --from e70     # (re)submit E70 only
#   bash teacher_70b/submit_pipeline.sh --resume-t70   # resume a timed-out T70 (then S70 -> E70 depend on it)
set -euo pipefail
T70=/path/to/REPO_ROOT/stage2/circuit/hpc_bundle/teacher_70b
S=$T70/scripts
MANIFEST=$T70/run_manifest.json
FROM=t70
for a in "$@"; do
  case $a in --from) shift; FROM=$1;; --from=*) FROM=${a#--from=};; --resume-t70) FROM=t70;; esac
done
T70_JOB=""; S70_JOB=""; E70_JOB=""
if [ "$FROM" = "t70" ]; then
  T70_JOB=$(sbatch --parsable "$S/stage2_circuit_70b_teacher_data.sbatch")
  echo "T70 job $T70_JOB"
fi
if [ "$FROM" = "t70" ] || [ "$FROM" = "s70" ]; then
  DEP=${T70_JOB:+--dependency=afterok:$T70_JOB}
  S70_JOB=$(sbatch --parsable $DEP "$S/stage2_circuit_train_70b_distilled_8b.sbatch")
  echo "S70 job $S70_JOB ${DEP}"
fi
DEP=${S70_JOB:+--dependency=afterok:$S70_JOB}
E70_JOB=$(sbatch --parsable $DEP "$S/stage2_circuit_eval_70b_distilled_official300.sbatch")
echo "E70 job $E70_JOB ${DEP}"
python3 - "$MANIFEST" "$FROM" "$T70_JOB" "$S70_JOB" "$E70_JOB" <<'PY'
import json, os, sys, time
path, frm, t70, s70, e70 = sys.argv[1:]
m = json.load(open(path)) if os.path.exists(path) else {"submissions": []}
m["submissions"].append({"submitted_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "from": frm,
    "jobs": {"T70": t70 or None, "S70": s70 or None, "E70": e70 or None},
    "commands": {"T70": "sbatch --parsable teacher_70b/scripts/stage2_circuit_70b_teacher_data.sbatch" if t70 else None,
                 "S70": f"sbatch --parsable --dependency=afterok:{t70} teacher_70b/scripts/stage2_circuit_train_70b_distilled_8b.sbatch" if s70 else None,
                 "E70": f"sbatch --parsable --dependency=afterok:{s70} teacher_70b/scripts/stage2_circuit_eval_70b_distilled_official300.sbatch" if e70 else None},
    "submitted_from": os.uname().nodename})
json.dump(m, open(path, "w"), indent=1)
print("run manifest ->", path)
PY
