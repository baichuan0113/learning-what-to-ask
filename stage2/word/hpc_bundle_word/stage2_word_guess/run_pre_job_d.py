"""Job W-A driver (plan section 5): phases A-H, restartable, idempotent (finished phases are skipped).

    python stage2_word_guess/run_pre_job_d.py [--workers 32] [--phase-from C] [--regression-limit 400]

A pool -> B bank -> C Stage-1 regression (official 400, exact) -> D master traces -> E trace QC -> F SFT compile + QC ->
G freeze v1 -> H readiness report (docs/stage2_word_pre_job_d_report.md ending READY / NOT READY; exit 0 iff READY).
If the frozen manifest exists and verifies, everything is skipped (READY).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from common import BANK_DIR, BUNDLE, SFT_DIR, TRACES_DIR, write_json_atomic, write_text_atomic  # noqa: E402

PHASES = "ABCDEFGH"
REPORT = os.path.join(BUNDLE, "docs", "stage2_word_pre_job_d_report.md")
PY = sys.executable


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd: list, name: str) -> int:
    log(f"phase {name}: {' '.join(os.path.relpath(c, BUNDLE) if c.startswith(BUNDLE) else c for c in cmd)}")
    return subprocess.call(cmd, cwd=BUNDLE)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 8) - 1))
    ap.add_argument("--phase-from", default="A", dest="phase_from")
    ap.add_argument("--regression-limit", type=int, default=None, dest="regression_limit", help="debug only; the readiness report requires the full 400")
    args = ap.parse_args(argv)
    t0 = time.time()
    status = {"started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "phases": {}, "workers": args.workers}
    from freeze import MANIFEST_PATH, verify
    if os.path.exists(MANIFEST_PATH) and verify()["ok"] and args.phase_from == "A":
        log("frozen v1 exists and verifies -> W-A already complete (READY)")
        return 0
    start = PHASES.index(args.phase_from.upper())
    s2 = os.path.join(BUNDLE, "stage2_word_guess")

    def phase(name, cmd, required=True):
        if PHASES.index(name) < start:
            status["phases"][name] = "skipped (phase-from)"
            return 0
        rc = run(cmd, name)
        status["phases"][name] = "ok" if rc == 0 else f"FAILED rc={rc}"
        if rc != 0 and required:
            log(f"phase {name} FAILED (rc {rc}) -> STOP")
            write_json_atomic(os.path.splitext(REPORT)[0] + ".json", status)
            write_text_atomic(REPORT, f"# W-A readiness\n\nphase {name} FAILED (rc {rc}); see the job log.\n\n**NOT READY**\n")
            sys.exit(rc)
        return rc

    phase("A", [PY, os.path.join(s2, "word_pool.py")])
    phase("B", [PY, os.path.join(s2, "episode_bank.py")])
    reg_cmd = [PY, os.path.join(s2, "stage1_regression.py"), "--workers", str(args.workers)]
    if args.regression_limit:
        reg_cmd += ["--limit", str(args.regression_limit)]
    phase("C", reg_cmd)
    phase("D", [PY, os.path.join(s2, "master_traces.py"), "--generate", "--workers", str(args.workers)])
    phase("E", [PY, os.path.join(s2, "master_traces.py"), "--validate"])
    phase("F", [PY, os.path.join(s2, "compile_sft.py"), "--compile", "--validate"])
    phase("G", [PY, os.path.join(s2, "freeze.py")])
    # H readiness
    reg = json.load(open(os.path.join(BUNDLE, "docs", "stage2_word_stage1_regression.json")))
    tqc = json.load(open(os.path.join(TRACES_DIR, "qc.json")))
    sqc = json.load(open(os.path.join(SFT_DIR, "qc.json")))
    frz = verify()
    checks = {"Stage-1 regression exact on all 400 official rows": bool(reg["all_exact"]) and reg["n_rows"] == 400,
              "Master-trace QC PASS": tqc["status"] == "PASS", "SFT QC PASS": sqc["status"] == "PASS",
              "Frozen v1 verifies": frz["ok"]}
    ready = all(checks.values())
    bank = json.load(open(os.path.join(BANK_DIR, "manifest.json")))
    L = ["# W-A readiness report (Stage-2 Word Guess pre-Job-D)", "",
         f"Generated {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')} on {os.uname().nodename}; wall {(time.time() - t0) / 60:.1f} min; workers {args.workers}", "",
         "| check | status |", "|---|---|"] + [f"| {k} | {'PASS' if v else 'FAIL'} |" for k, v in checks.items()]
    L += ["", f"bank: {bank['n_rows']} episodes, {sum(bank['n_vocab'].values())} vocabularies, rows sha256 {bank['rows_sha256'][:16]}...; frozen files {frz['n_files']}", "",
          "Teacher quality on the bank (mean attempts / Success@3):"]
    for t, ss in tqc["teachers"].items():
        L.append("- " + t + ": " + ", ".join(f"{sp} {s['mean_attempts']:.3f} / {s['success_at_3']:.3f}" for sp, s in ss.items()))
    if tqc.get("identical_sequence_rate_elbo_eig_vs_exact_eig") is not None:
        L.append(f"- ELBO+EIG vs Exact Bayes+EIG identical guess sequences: {tqc['identical_sequence_rate_elbo_eig_vs_exact_eig']:.4f}")
    if tqc.get("soft_warn"):
        L += ["", "Soft warnings:"] + [f"- {w}" for w in tqc["soft_warn"]]
    L += ["", "**READY**" if ready else "**NOT READY**", ""]
    write_text_atomic(REPORT, "\n".join(L))
    status.update(checks=checks, ready=ready, wall_time_s=time.time() - t0)
    write_json_atomic(os.path.splitext(REPORT)[0] + ".json", status)
    log("\n".join(L))
    return 0 if ready else 1


if __name__ == "__main__":
    sys.exit(main())
