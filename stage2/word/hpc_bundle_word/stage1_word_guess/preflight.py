"""Login-node preflight for the Stage-1 Word Guess job (CPU only): frozen manifest audit, tests, sbatch shape + symlink,
fresh output dir, versions.  Ends with READY FOR SBATCH / NOT READY; writes docs/stage1_word_guess_preflight.md."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

SBATCH = "/path/to/REPO_ROOT/stage2/word/scripts/stage2_word_stage1_eval.sbatch"
SYMLINK = "/path/to/REPO_ROOT/scripts/stage2_word_stage1_eval.sbatch"
REPORT = os.path.join(BUNDLE, "docs", "stage1_word_guess_preflight.md")


def main() -> int:
    R, hard = {}, []

    def check(name, ok, detail=""):
        R[name] = {"status": "PASS" if ok else "FAIL", "detail": str(detail)}
        if not ok:
            hard.append(name)

    try:
        from data import audit, load_manifest
        m = load_manifest()
        raw = [{"key": r["key"], "controller": {"wordle_vocab": r["wordle_vocab"], "secret_word": r["secret_word"], "num_tries": r["num_tries"],
                                                 "word_length": r["word_length"]}, "user_simulator_cfg_str": r["user_simulator_cfg_str"]} for r in m["rows"]]
        a = audit(raw)
        check("Frozen official manifest: 400 rows, 10 vocabularies x 40 secrets, rule-based simulator on every row", True,
              f"revision {m['dataset_revision'][:12]}, rows sha256 {m['manifest_sha256'][:12]}, num_tries {a['num_tries_distribution']}")
    except Exception as e:                                                   # noqa: BLE001
        check("Frozen official manifest: 400 rows, 10 vocabularies x 40 secrets, rule-based simulator on every row", False, repr(e))
    try:
        from feedback import feedback_names, wordle_feedback
        check("Official instruction example SPARK/PROOF", feedback_names(wordle_feedback("SPARK", "PROOF")) == "yellow,yellow,grey,grey,grey")
    except Exception as e:                                                   # noqa: BLE001
        check("Official instruction example SPARK/PROOF", False, repr(e))
    r = subprocess.run([sys.executable, "-m", "pytest", os.path.join(HERE, "tests"), "-q", "-p", "no:cacheprovider"], cwd=BUNDLE, capture_output=True, text=True)
    last = (r.stdout.strip().splitlines() or ["(no output)"])[-1]
    check("Pytest suite (feedback / belief / EIG / leakage / end-to-end smoke)", r.returncode == 0, last)
    s = open(SBATCH).read() if os.path.exists(SBATCH) else ""
    body = "\n".join(l for l in s.splitlines() if not l.strip().startswith("#"))
    check("Sbatch (batch, CPU-only, tests -> 3 methods x 5 seeds -> aggregate -> plots -> tex -> manifest, no sbatch inside)",
          'CUDA_VISIBLE_DEVICES=""' in body and "--method elbo_eig" in body and "--method elbo_random" in body and "--method exact_eig" in body
          and "--seeds 0 1 2 3 4" in body and "--max-turns 40" in body and "aggregate.py" in body and "make_plots.py" in body
          and "make_section_tex.py" in body and "make_manifest.py" in body and "sbatch " not in body, SBATCH)
    check("Sbatch symlinked from ~/paper_distilliation/scripts/", os.path.islink(SYMLINK) and os.path.realpath(SYMLINK) == os.path.realpath(SBATCH), SYMLINK)
    out = os.path.join(BUNDLE, "results", "word_guess")
    check("Output directory fresh (no summary yet)", not os.path.exists(os.path.join(out, "summary", "summary.json")), out)
    try:
        import matplotlib, scipy, torch, numpy
        check("Packages (numpy / scipy / torch / matplotlib)", True, f"{numpy.__version__} / {scipy.__version__} / {torch.__version__} / {matplotlib.__version__}")
    except Exception as e:                                                   # noqa: BLE001
        check("Packages (numpy / scipy / torch / matplotlib)", False, repr(e))
    R["sbatch NOT executed by this preflight"] = {"status": "PASS", "detail": "submission is a separate, explicit step"}
    ready = not hard
    L = ["# Preflight: Stage 1 Word Guess (Section 2.3) evaluation job\n", f"Generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')} on {os.uname().nodename}\n",
         "| Check | Status | Detail |", "|---|---|---|"] + [f"| {k} | {v['status']} | {v['detail']} |" for k, v in R.items()]
    L += ["", "```text", "READY FOR SBATCH" if ready else "NOT READY: " + ", ".join(hard), "```", ""]
    if ready:
        L += ["```text", f"Submit:            sbatch {SYMLINK}", "```", ""]
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w") as f:
        f.write("\n".join(L))
    with open(REPORT[:-3] + ".json", "w") as f:
        json.dump(R, f, indent=1)
    print("\n".join(L))
    return 0 if ready else 1


if __name__ == "__main__":
    sys.exit(main())
