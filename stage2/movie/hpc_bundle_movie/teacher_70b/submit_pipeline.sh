#!/bin/bash
# Submit the movie strong-teacher pipeline as a Slurm dependency chain (plan section 20) and record every job id in
# hpc_bundle_movie/run_manifest.json.  Run only after teacher_70b/preflight_t70.py printed READY FOR SBATCH.
#   bash teacher_70b/submit_pipeline.sh                 # M-T70 -> M-S70 (afterok)
#   bash teacher_70b/submit_pipeline.sh --with-d5       # ... -> M-D5 student training (afterok:S70)
#   bash teacher_70b/submit_pipeline.sh --from s70      # (re)submit S70 [-> D5] only (T70 artifacts complete)
#   bash teacher_70b/submit_pipeline.sh --resume-t70    # resume a timed-out T70 (S70 [-> D5] depend on it)
set -euo pipefail
BUNDLE=/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie
S=$BUNDLE/scripts
MANIFEST=$BUNDLE/run_manifest.json
FROM=t70; WITH_D5=0
for a in "$@"; do
  case $a in --from=*) FROM=${a#--from=};; --from) ;; s70|t70|d5) FROM=$a;; --resume-t70) FROM=t70;; --with-d5) WITH_D5=1;;
             *) echo "unknown argument $a"; exit 2;; esac
done
T70_JOB=""; S70_JOB=""; D5_JOB=""
if [ "$FROM" = "t70" ]; then
  T70_JOB=$(sbatch --parsable "$S/stage2_movie_70b_teacher_data.sbatch"); echo "M-T70 job $T70_JOB"
fi
if [ "$FROM" = "t70" ] || [ "$FROM" = "s70" ]; then
  DEP=${T70_JOB:+--dependency=afterok:$T70_JOB}
  S70_JOB=$(sbatch --parsable $DEP "$S/stage2_movie_70b_sft_compile.sbatch"); echo "M-S70 job $S70_JOB ${DEP}"
fi
if [ "$WITH_D5" = 1 ] || [ "$FROM" = "d5" ]; then
  DEP=${S70_JOB:+--dependency=afterok:$S70_JOB}
  D5_JOB=$(sbatch --parsable $DEP "$S/stage2_movie_train_llama31_70b_instruct_llama31_8b.sbatch"); echo "M-D5 job $D5_JOB ${DEP}"
fi
python3 - "$MANIFEST" "$FROM" "$T70_JOB" "$S70_JOB" "$D5_JOB" <<'PY'
import json, os, sys, time
path, frm, t70, s70, d5 = sys.argv[1:]
m = json.load(open(path)) if os.path.exists(path) else {"jobs": []}
now = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())
who = "agent (authorised by the user 2026-09-12)"
for job, name, jid, script, dep, pre in (
        ("M-T70", "s2_movie_t70_teacher_data", t70, "scripts/stage2_movie_70b_teacher_data.sbatch", None, "teacher_70b/docs/stage2_movie_t70_preflight.md"),
        ("M-S70", "s2_movie_s70_sft_compile", s70, "scripts/stage2_movie_70b_sft_compile.sbatch", t70 or None, "teacher_70b/docs/stage2_movie_t70_preflight.md"),
        ("M-D5", "s2_movie_d_llama31_70b_instruct", d5, "scripts/stage2_movie_train_llama31_70b_instruct_llama31_8b.sbatch", s70 or None,
         "teacher_70b/docs/stage2_movie_70b_distilled_8b_training_preflight.md (written by M-S70)")):
    if jid:
        m["jobs"].append({"job": job, "name": name, "slurm_job_id": jid, "partition": "batch", "submitted_utc": now, "script": script,
                          "dependency": f"afterok:{dep}" if dep else None, "preflight": pre, "submitted_from": os.uname().nodename,
                          "submitted_by": who, "note": f"submit_pipeline.sh --from {frm}"})
json.dump(m, open(path, "w"), indent=1)
print("run manifest ->", path)
PY
