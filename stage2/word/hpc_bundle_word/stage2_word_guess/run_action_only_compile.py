"""Job 3 driver (phase 2c): compile + QC + freeze the action-only SFT datasets of the ELBO+Random and Exact Bayes+EIG
teachers from the frozen v1 master traces (identical recipe to the frozen elbo_eig_action_only dataset).  Idempotent: if
frozen/word_pre_job_d_v1_action_only exists and verifies (and the v1 freeze verifies) nothing is recompiled.  Run by
collab/job3_action_only_students.sbatch right after run_pre_job_d.py and run_v2_compile.py (both hash-frozen / untouched).

    python stage2_word_guess/run_action_only_compile.py
Writes docs/stage2_word_action_only_compile_report.md ending in READY / NOT READY; exit 0 iff READY.
"""

from __future__ import annotations

import datetime
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from common import BUNDLE, SFT_DIR, relpath, write_text_atomic  # noqa: E402
from compile_sft_action_only import QC_NAME, REPORT_NAME  # noqa: E402
from freeze import verify as verify_v1  # noqa: E402
from freeze_action_only import FROZEN_NAME_AO, MANIFEST_PATH_AO, verify as verify_ao  # noqa: E402

PY = sys.executable
REPORT = os.path.join(BUNDLE, "docs", "stage2_word_action_only_compile_report.md")


def log(msg: str) -> None:
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd: list, name: str) -> int:
    log(f"phase {name}: {' '.join(os.path.relpath(c, BUNDLE) if c.startswith(BUNDLE) else c for c in cmd)}")
    return subprocess.run(cmd, cwd=BUNDLE).returncode


def write_report(status: str, lines: list) -> None:
    body = ["# Job 3 readiness (action-only SFT for ELBO+Random / Exact Bayes+EIG)", "",
            f"Generated {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')} on {os.uname().nodename}", ""]
    body += lines + ["", f"**{status}**", ""]
    write_text_atomic(REPORT, "\n".join(body))


def qc_lines(qc: dict) -> list:
    lines = [f"- action-only SFT QC status: {qc['status']} (tokenizer {qc.get('tokenizer') or 'unavailable'})"]
    for name, d in qc["datasets"].items():
        for split, s in d["stats"].items():
            lines.append(f"- {name}/{split}: {s['n']} dialogues, mean attempts {s['attempts_mean']:.3f}, tokens max {s.get('tokens_max', 'n/a')}, "
                         f"> max_seq {s.get('n_over_max_seq', 'n/a')}")
        for h in d.get("hard_fail", []):
            lines.append(f"- FAIL {h}")
    return lines


def main(argv=None) -> int:
    v1 = verify_v1()
    if not v1["ok"]:
        write_report("NOT READY", [f"- v1 freeze MISMATCH: {v1['bad'][:5]}"])
        log("v1 freeze does not verify -> STOP")
        return 1
    if os.path.exists(MANIFEST_PATH_AO):
        v = verify_ao()
        if v["ok"]:
            qc = json.load(open(os.path.join(SFT_DIR, QC_NAME)))
            write_report("READY", [f"- v1 freeze verified ({v1['n_files']} files)",
                                   f"- frozen {FROZEN_NAME_AO} already exists and verifies ({v['n_files']} files); skipped recompile"] + qc_lines(qc))
            log(f"frozen {FROZEN_NAME_AO} verifies ({v['n_files']} files) -> skip")
            return 0
        write_report("NOT READY", [f"- frozen {FROZEN_NAME_AO} exists but does NOT verify: {v['bad'][:5]}",
                                   "- a listed file changed after the freeze; inspect, then re-freeze explicitly with "
                                   "`python stage2_word_guess/freeze_action_only.py --force` (never done implicitly)"])
        log(f"frozen {FROZEN_NAME_AO} MISMATCH {v['bad'][:5]} -> STOP (re-freeze needs --force)")
        return 1
    rc = run([PY, os.path.join(HERE, "compile_sft_action_only.py"), "--compile", "--validate", "--require-tokenizer"], "F3 (compile + QC action-only)")
    if rc != 0:
        write_report("NOT READY", [f"- phase F3 FAILED rc={rc}; see {relpath(os.path.join(SFT_DIR, REPORT_NAME))}"])
        return 1
    rc = run([PY, os.path.join(HERE, "freeze_action_only.py")], "G3 (freeze action-only)")
    if rc != 0:
        write_report("NOT READY", [f"- phase G3 FAILED rc={rc}"])
        return 1
    v = verify_ao()
    qc = json.load(open(os.path.join(SFT_DIR, QC_NAME)))
    lines = [f"- v1 freeze verified ({v1['n_files']} files)", f"- frozen {FROZEN_NAME_AO}: {v['n_files']} files, {'OK' if v['ok'] else 'MISMATCH'}"] + qc_lines(qc)
    ok = qc["status"] == "PASS" and v["ok"]
    write_report("READY" if ok else "NOT READY", lines)
    log("READY" if ok else "NOT READY")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
