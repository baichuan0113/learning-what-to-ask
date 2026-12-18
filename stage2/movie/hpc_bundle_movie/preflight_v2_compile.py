"""Login-node preflight for Job M-C2 (v2 SFT compile): CPU only.  Checks the frozen v1 set verifies, the v2 code compiles
and its tests pass, prompts_v2 exist with a hash != v1, the traces of the four Bayesian teachers carry beliefs, the v2
frozen list does not exist yet, the sbatch script + symlink, and the v2 training config/sbatch for the next job.
Writes docs/stage2_movie_c2_preflight.md; ends with READY FOR SBATCH / NOT READY."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
os.environ.setdefault("MTP_OFFLINE", "1")

SBATCH = os.path.join(HERE, "scripts", "stage2_movie_v2_sft_compile.sbatch")
SYMLINK = "/path/to/REPO_ROOT/scripts/stage2_movie_v2_sft_compile.sbatch"
TRAIN_SBATCH = "/path/to/REPO_ROOT/scripts/stage2_movie_train_elbo_eig_v2_llama31_8b.sbatch"
REPORT = os.path.join(HERE, "docs", "stage2_movie_c2_preflight.md")


def main() -> int:
    R, hard = {}, []

    def check(name, ok, detail=""):
        R[name] = {"status": "PASS" if ok else "FAIL", "detail": str(detail)}
        if not ok:
            hard.append(name)

    r = subprocess.run(["sha256sum", "--quiet", "-c", "data/movie_recommendation/frozen/movie_pre_job_d_v1_sha256.txt"],
                       cwd=HERE, capture_output=True, text=True)
    check("Frozen v1 set verifies (traces, prompts, parser code untouched)", r.returncode == 0, (r.stdout + r.stderr).strip()[:200] or "all files match")
    try:
        from sft_format import load_prompts
        from sft_format_v2 import load_prompts_v2
        p1, p2 = load_prompts(), load_prompts_v2()
        check("prompts_v2 present, template hash != v1", p2["template_sha256"] != p1["template_sha256"], p2["template_sha256"])
    except Exception as e:                                                   # noqa: BLE001
        check("prompts_v2 present, template hash != v1", False, repr(e))
    for f in ("sft_format_v2.py", "compile_sft_dataset_v2.py", "validate_sft_dataset_v2.py", "report_sft_dataset_v2.py", "freeze_v2.py"):
        r = subprocess.run([sys.executable, "-m", "py_compile", os.path.join(HERE, f)], capture_output=True, text=True)
        check(f"{f} compiles", r.returncode == 0, r.stderr.strip()[:200])
    try:
        from master_trace_schema import TEACHERS, iter_jsonl, trace_path
        ok, det = True, {}
        for t in TEACHERS:
            for split in ("train", "val"):
                p = trace_path(os.path.join(HERE, "data", "movie_recommendation", "master_traces"), split, t)
                first = next(iter_jsonl(p))
                good = first.get("theta_hat_by_turn") is not None and len(first["theta_hat_by_turn"]) == 11 and first["theta_hat_by_turn"][0] is not None
                ok &= good
                det[f"{split}/{t}"] = "belief ok" if good else "NO BELIEF"
        check("Four Bayesian teachers' traces carry theta_hat_by_turn (11 entries)", ok, det)
    except Exception as e:                                                   # noqa: BLE001
        check("Four Bayesian teachers' traces carry theta_hat_by_turn (11 entries)", False, repr(e))
    fz = os.path.join(HERE, "data", "movie_recommendation", "frozen", "movie_v2_sft_sha256.txt")
    check("v2 frozen list does not exist yet", not os.path.exists(fz), fz)
    for d in ("data/movie_recommendation/sft/movie_sft_v2", "data/movie_recommendation/sft/movie_sft_v2a"):
        check(f"Output dir new: {d}", not os.path.exists(os.path.join(HERE, d)), d)
    s = open(SBATCH).read() if os.path.exists(SBATCH) else ""
    check("Compile sbatch (batch, CPU-only, compile x2 -> QC x2 -> report x2 -> freeze -> D2-1 preflight, no sbatch inside)",
          "compile_sft_dataset_v2.py" in s and "validate_sft_dataset_v2.py" in s and "freeze_v2.py" in s and "validate_training_setup.py" in s
          and 'CUDA_VISIBLE_DEVICES=""' in s and "sbatch " not in "\n".join(l for l in s.splitlines() if not l.strip().startswith("#")), SBATCH)
    check("Compile sbatch symlinked from ~/paper_distilliation/scripts/", os.path.islink(SYMLINK) and os.path.realpath(SYMLINK) == os.path.realpath(SBATCH), SYMLINK)
    check("v2 training config + sbatch symlink exist (next job M-D2-1)",
          os.path.exists(os.path.join(HERE, "training", "configs", "elbo_eig_v2_llama31_8b_lora_seed0.yaml")) and os.path.islink(TRAIN_SBATCH), TRAIN_SBATCH)
    r = subprocess.run([sys.executable, "-m", "pytest", os.path.join(HERE, "tests", "test_sft_v2.py"), "-q", "-p", "no:cacheprovider"],
                       cwd=HERE, capture_output=True, text=True)
    last = (r.stdout.strip().splitlines() or ["(no output)"])[-1]
    check("Pytest tests/test_sft_v2.py", r.returncode == 0, last)
    r = subprocess.run([sys.executable, "-m", "pytest", os.path.join(HERE, "training", "tests"), "-q", "-p", "no:cacheprovider"],
                       cwd=HERE, capture_output=True, text=True)
    last = (r.stdout.strip().splitlines() or ["(no output)"])[-1]
    check("Pytest training/tests (v1 behaviour unchanged after the protocol switch)", r.returncode == 0, last)
    R["sbatch NOT executed by this preflight"] = {"status": "PASS", "detail": "submission is a separate, explicit step"}
    ready = not hard
    L = ["# Preflight: Job M-C2 (v2 belief-scratchpad SFT compile)\n", f"Generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')} on {os.uname().nodename}\n",
         "| Check | Status | Detail |", "|---|---|---|"] + [f"| {k} | {v['status']} | {v['detail']} |" for k, v in R.items()]
    L += ["", "```text", "READY FOR SBATCH" if ready else "NOT READY: " + ", ".join(hard), "```", ""]
    if ready:
        L += ["```text", f"Submit:            sbatch {SYMLINK}", f"Then (afterok):    sbatch --dependency=afterok:<M-C2> {TRAIN_SBATCH}", "```", ""]
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w") as f:
        f.write("\n".join(L))
    with open(REPORT[:-3] + ".json", "w") as f:
        json.dump(R, f, indent=1)
    print("\n".join(L))
    return 0 if ready else 1


if __name__ == "__main__":
    sys.exit(main())
