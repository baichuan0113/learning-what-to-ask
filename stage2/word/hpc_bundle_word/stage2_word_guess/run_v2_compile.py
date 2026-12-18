"""Job W-C2 driver: compile + QC + freeze the v2 (letter-level scratchpad) SFT datasets from the frozen v1 traces.
Idempotent: if frozen/word_sft_v2 exists and verifies, nothing is recompiled.  Run by the collaborator jobs right after
run_pre_job_d.py (which is hash-frozen and therefore not extended).

    python stage2_word_guess/run_v2_compile.py
Writes docs/stage2_word_v2_compile_report.md ending in READY / NOT READY.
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
from common import BUNDLE, write_text_atomic  # noqa: E402
from compile_sft_v2 import SFT_DIR_V2  # noqa: E402
from freeze import verify as verify_v1  # noqa: E402
from freeze_v2 import MANIFEST_PATH_V2, verify as verify_v2  # noqa: E402

PY = sys.executable
REPORT = os.path.join(BUNDLE, "docs", "stage2_word_v2_compile_report.md")


def log(msg: str) -> None:
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd: list, name: str) -> int:
    log(f"phase {name}: {' '.join(os.path.relpath(c, BUNDLE) if c.startswith(BUNDLE) else c for c in cmd)}")
    return subprocess.run(cmd, cwd=BUNDLE).returncode


def write_report(status: str, lines: list) -> None:
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    body = ["# W-C2 readiness (v2 letter-level scratchpad SFT)", "", f"Generated {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}", ""]
    body += lines + ["", f"**{status}**", ""]
    write_text_atomic(REPORT, "\n".join(body))


def main(argv=None) -> int:
    v1 = verify_v1()
    if not v1["ok"]:
        write_report("NOT READY", [f"- v1 freeze MISMATCH: {v1['bad'][:5]}"])
        log("v1 freeze does not verify -> STOP")
        return 1
    if os.path.exists(MANIFEST_PATH_V2) and verify_v2()["ok"]:
        v = verify_v2()
        qc = json.load(open(os.path.join(SFT_DIR_V2, "qc.json")))
        write_report("READY", [f"- frozen word_sft_v2 already exists and verifies ({v['n_files']} files); QC status {qc['status']} (skipped recompile)"])
        log(f"frozen word_sft_v2 verifies ({v['n_files']} files) -> skip")
        return 0
    rc = run([PY, os.path.join(HERE, "compile_sft_v2.py"), "--compile", "--validate"], "F2 (compile + QC v2)")
    if rc != 0:
        write_report("NOT READY", [f"- phase F2 FAILED rc={rc}; see {os.path.relpath(SFT_DIR_V2, BUNDLE)}/report.md"])
        return 1
    rc = run([PY, os.path.join(HERE, "freeze_v2.py")], "G2 (freeze v2)")
    if rc != 0:
        write_report("NOT READY", [f"- phase G2 FAILED rc={rc}"])
        return 1
    v = verify_v2()
    qc = json.load(open(os.path.join(SFT_DIR_V2, "qc.json")))
    lines = [f"- v1 freeze verified ({v1['n_files']} files)", f"- v2 SFT QC status: {qc['status']}", f"- frozen word_sft_v2: {v['n_files']} files, {'OK' if v['ok'] else 'MISMATCH'}"]
    for name, d in qc["datasets"].items():
        for split, s in d["stats"].items():
            lines.append(f"- {name}/{split}: {s['n']} dialogues, tokens max {s.get('tokens_max', 'n/a')}, > max_seq {s.get('n_over_max_seq', 'n/a')}")
    ok = qc["status"] == "PASS" and v["ok"]
    write_report("READY" if ok else "NOT READY", lines)
    log("READY" if ok else "NOT READY")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
