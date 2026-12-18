"""results/word_guess/run_manifest.json (plan section 24): dataset revision + hashes, versions, seeds, budget, ELBO settings,
commit threshold, exact command lines, code hashes, Slurm job, the official-simulator / normalised-attempt audit notes.

    python stage1_word_guess/make_manifest.py --root results/word_guess --out results/word_guess/run_manifest.json
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from beliefs import ELBO_LR_DEFAULT, ELBO_STEPS_DEFAULT  # noqa: E402
from data import MANIFEST_PATH, load_manifest, sha256_file  # noqa: E402
from policies import COMMIT_THRESHOLD  # noqa: E402

CODE = ["feedback.py", "data.py", "env.py", "beliefs.py", "eig.py", "policies.py", "run_eval.py", "aggregate.py",
        "make_plots.py", "make_section_tex.py", "make_manifest.py"]


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=BUNDLE, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:                                                        # noqa: BLE001
        return "not a git repository (code hashes recorded instead)"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--slurm-script", default=None, dest="slurm_script")
    args = ap.parse_args(argv)
    import numpy, torch
    m = load_manifest()
    runs = {}
    for meth in ("elbo_eig", "elbo_random", "exact_eig"):
        p = os.path.join(args.root, meth, "run_info.json")
        if os.path.exists(p):
            with open(p) as f:
                runs[meth] = json.load(f)
    out = {"created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "git_commit": git_commit(),
           "dataset": {"name": m["dataset"], "subset": m["subset"], "split": m["split"], "revision": m["dataset_revision"],
                       "source_file": m["source_file"], "source_file_sha256": m["source_file_sha256"],
                       "instruction_file_sha256": m["instruction_file_sha256"], "manifest": os.path.relpath(MANIFEST_PATH, BUNDLE),
                       "manifest_rows_sha256": m["manifest_sha256"], "num_rows": m["num_rows"], "audit": m["audit"]},
           "versions": {"python": platform.python_version(), "numpy": numpy.__version__, "torch": torch.__version__,
                        "scipy": __import__("scipy").__version__, "hostname": platform.node()},
           "settings": {"seeds": [0, 1, 2, 3, 4], "max_turns": m["max_turns"], "beta": 1.0, "epsilon": 1e-6,
                        "elbo_optimizer": "Adam on logits, exact expectation over the 40 hypotheses, float64",
                        "elbo_steps": ELBO_STEPS_DEFAULT, "elbo_lr": ELBO_LR_DEFAULT,
                        "elbo_convergence_criterion": "KL(q_ELBO || analytic softened posterior) < 1e-4 on every update (recorded per episode)",
                        "elbo_calibration_probe": {"lr_0.05": {"100": 2.2e-1, "400": 3.1e-2, "1600": 3.2e-3, "6400": 1.16e-4},
                                                   "lr_0.5": {"400": 8.5e-5, "800": 7.1e-5}, "note": "max KL over 20 probe trajectories on official vocabularies",
                                                   "full_run_steps400": "max KL 1.42e-4; 8.9% (EIG) / 24.3% (Random) of updates above 1e-4 -> results/word_guess_prelim_steps400/",
                                                   "worst_contexts_replay": {"lr_0.5_steps_800": 1.01e-4, "lr_0.5_steps_1600": 5.03e-5, "lr_1.0_steps_800": 5.2e-7}},
                        "commit_threshold": COMMIT_THRESHOLD, "tie_break": "max EIG; then max posterior q(a); then earliest vocabulary index",
                        "tie_tolerance": {"exact_eig": 1e-12, "elbo_eig": 1e-4,
                                          "measured": "ELBO EIG spread within exact ties <= 7.0e-5; smallest genuine exact-EIG gap 2.8e-4 (20 probe trajectories)"},
                        "prior": "uniform over the 40 vocabulary words", "legal_actions": "all unguessed vocabulary words",
                        "unsolved_attempts_rule": "unsolved episodes count max_turns (40) attempts",
                        "num_tries_field": "logged (3 on every row), NOT used as the turn budget (MTP paper: 40 turns)"},
           "commands": {k: v.get("command") for k, v in runs.items()},
           "runs": {k: {kk: vv for kk, vv in v.items() if kk != "code_sha256"} for k, v in runs.items()},
           "code_sha256": {f: sha256_file(os.path.join(HERE, f)) for f in CODE if os.path.exists(os.path.join(HERE, f))},
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "slurm_script": args.slurm_script,
           "audits": {
               "official_simulator_source": "NOT LOCATED (HF dataset card / arXiv page carry no code link; the author's GitHub has no MTP "
                                            "repository; nothing under ~/paper_distilliation or the conda envs). Feedback = standard two-pass "
                                            "Wordle rule; the official instruction's SPARK/PROOF example is reproduced and unit-tested.",
               "normalized_attempts_scorer": "NOT LOCATED; not reverse-engineered (plan section 17). Primary metrics: raw mean / median "
                                             "attempts and Success@k."}}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"manifest -> {args.out} ({len(runs)} runs recorded)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
