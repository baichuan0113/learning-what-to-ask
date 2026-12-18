"""Login-node preflight for the read-out diagnostics job (CPU only, no model weights loaded).

    python evaluation/diagnostics/preflight_readout.py --config evaluation/diagnostics/configs/readout_diagnostics.yaml \
        [--allow-pending-official]   # the job is submitted with afterok on the official evaluation

Ends with READY FOR SBATCH or NOT READY; writes evaluation/diagnostics/docs/stage2_movie_readout_preflight.md (+ .json).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from readout_probes import (BUNDLE, OFFICIAL, TEACHER_70B, E, load_cfg, out_dir, resolve, student_info,  # noqa: E402
                            synthetic_episodes, trace_path, traces_dir_of, traces_for)

sys.path.insert(0, OFFICIAL)
from preflight_official1000 import freeze_adapter_hash, training_report_ok  # noqa: E402

DEFAULT_SLURM = os.path.join(BUNDLE, "scripts", "stage2_movie_readout_diagnostics.sbatch")
SYMLINK_SLURM = "/path/to/REPO_ROOT/scripts/stage2_movie_readout_diagnostics.sbatch"
DEFAULT_REPORT = os.path.join(HERE, "docs", "stage2_movie_readout_preflight.md")
SEC_PER_GENERATION = 2.5      # one 32-token final over a ~3.4k-token prompt (bf16, A100); M-E measured ~2.5 s/turn


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--slurm-script", default=DEFAULT_SLURM, dest="slurm_script")
    ap.add_argument("--report", default=DEFAULT_REPORT)
    ap.add_argument("--skip-pytest", action="store_true", dest="skip_pytest")
    ap.add_argument("--allow-pending-official", action="store_true", dest="allow_pending")
    args = ap.parse_args(argv)
    R, hard = {}, []

    def check(name, ok, detail="", soft=False):
        R[name] = {"status": "PASS" if ok else ("WARN" if soft else "FAIL"), "detail": str(detail)}
        if not ok and not soft:
            hard.append(name)

    try:
        cfg = load_cfg(args.config)
        check("Config + frozen official evaluation config load", True, cfg["_official"]["_config_path"])
    except Exception as e:                                                       # noqa: BLE001
        check("Config + frozen official evaluation config load", False, repr(e))
        cfg = None
    if cfg is not None:
        ocfg = cfg["_official"]
        conds = E.conditions_of(ocfg)
        for c in conds[1:]:
            s = student_info(ocfg, c)
            ad = s["adapter"]
            present = all(os.path.exists(os.path.join(ad, f)) for f in ("adapter_config.json", "adapter_model.safetensors"))
            check(f"{c}: adapter present", present, ad)
            if present:
                ok, det = training_report_ok(s["training_report"])
                check(f"{c}: training report COMPLETE + smoke 8/8/8", ok, det)
                status, sha, hok = freeze_adapter_hash(ad)
                check(f"{c}: adapter hash unchanged since frozen", hok and status == "verified", f"{status}: {sha[:16]}…")
        # official evaluation outputs
        off = resolve(cfg["official_eval_output_dir"])
        done = os.path.exists(os.path.join(off, "overall_results.json"))
        check("Official evaluation COMPLETE (overall_results.json)", done or args.allow_pending,
              off + ("" if done else " (pending; the job checks again at start)"), soft=args.allow_pending)
        # synthetic traces
        try:
            eps = synthetic_episodes(cfg)
            check(f"Synthetic split {cfg['synthetic_split']} = {cfg['prefix_synthetic']['rows']} rows",
                  len(eps) == int(cfg["prefix_synthetic"]["rows"]), len(eps))
            for t in list(cfg["bayesian_teachers"]) + [TEACHER_70B]:
                tr = traces_for(cfg, cfg["synthetic_split"], t)
                ok = len(tr) == len(eps) and all(tr[e["row_idx"]]["episode_id"] == e["episode_id"] for e in eps)
                check(f"Teacher traces on {cfg['synthetic_split']}: {t}", ok,
                      trace_path(traces_dir_of(cfg, t), cfg["synthetic_split"], t))
        except Exception as e:                                                   # noqa: BLE001
            check("Synthetic traces", False, repr(e))
        # prefix plan sanity
        own = {c: student_info(ocfg, c)["teacher"] if c != "base" else None for c in conds}
        check("Own-teacher mapping", all(v in cfg["bayesian_teachers"] + [TEACHER_70B] for c, v in own.items() if c != "base"), own)
        check("Expected teacher Success@10 on the official rows given for every Bayesian teacher",
              set(cfg["prefix_official"]["expected_teacher_success"]) == set(cfg["bayesian_teachers"]),
              cfg["prefix_official"]["expected_teacher_success"])
        check("Oracle = 200k particles / seed 0 / tau 0.1 (same reference posterior as the evaluation)",
              cfg["oracle"] == {"n_particles": 200000, "seed": 0, "tau": 0.1}, cfg["oracle"])
        out = out_dir(cfg)
        check("Output directory unique", not os.path.exists(os.path.join(out, "report.md")),
              out + (" (partial, resume allowed)" if os.path.exists(out) else ""))
        # slurm script
        s = open(args.slurm_script).read() if os.path.exists(args.slurm_script) else ""
        body = "\n".join(l for l in s.splitlines() if not l.strip().startswith("#"))
        check("Slurm script (batch, 6 x A100, rollouts + oracle + prefix + swap + report, no sbatch inside)",
              "--gres=gpu:6" in s and "--partition=batch" in s and "--part teacher_rollouts" in s and "--part oracle" in s
              and ("--part prefix" in s or "run_gpu_part prefix" in s) and ("--part swap" in s or "run_gpu_part swap" in s)
              and "readout_report.py" in s and "HF_HUB_OFFLINE=1" in body and "sbatch " not in body, args.slurm_script)
        check("Slurm script symlinked from ~/paper_distilliation/scripts/", os.path.islink(SYMLINK_SLURM)
              and os.path.realpath(SYMLINK_SLURM) == os.path.realpath(args.slurm_script), SYMLINK_SLURM)
        # wall-time estimate: generations per condition (max over conditions)
        n_syn = int(cfg["prefix_synthetic"]["rows"]) * 2
        n_off = int(cfg["prefix_official"]["rows"]) * 2
        n_swap = int(cfg["swap"]["rows"]) * (1 + len(cfg["swap"]["permutation_seeds"])) * len(cfg["swap"]["transcript_sources"])
        est_h = (n_syn + n_off + n_swap) * SEC_PER_GENERATION / 3600 + 0.75          # + rollouts/loads/oracle
        check("Estimated wall time fits the 4 h limit (one condition per GPU)", est_h < 3.6,
              f"~{est_h:.1f} h ({n_syn + n_off + n_swap} generations per condition at {SEC_PER_GENERATION} s + CPU phases)")
    if args.skip_pytest:
        R["Pytest suite (evaluation/diagnostics/tests)"] = {"status": "SKIP", "detail": "--skip-pytest"}
    else:
        r = subprocess.run([sys.executable, "-m", "pytest", os.path.join(HERE, "tests"), "-q", "-p", "no:cacheprovider"],
                           capture_output=True, text=True, cwd=BUNDLE)
        last = (r.stdout.strip().splitlines() or ["(no output)"])[-1]
        check("Pytest suite (evaluation/diagnostics/tests)", r.returncode == 0, last)
    R["sbatch NOT executed by this preflight"] = {"status": "PASS", "detail": "submission is a separate, explicit step"}
    ready = not hard
    L = ["# Preflight: read-out diagnostics (teacher-prefix read-out + attribute swap), six conditions\n",
         f"Generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')} on {os.uname().nodename} with {sys.executable}\n",
         "| Check | Status | Detail |", "|---|---|---|"]
    L += [f"| {k} | {v['status']} | {v['detail']} |" for k, v in R.items()]
    L += ["", "```text", "READY FOR SBATCH" if ready else "NOT READY: " + ", ".join(hard), "```", ""]
    if ready:
        L += ["```text", f"Submit:            sbatch [--dependency=afterok:<M-E job>] {SYMLINK_SLURM}", "```", ""]
    os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
    with open(args.report, "w") as f:
        f.write("\n".join(L))
    with open(os.path.splitext(args.report)[0] + ".json", "w") as f:
        json.dump(R, f, indent=1)
    print("\n".join(L))
    return 0 if ready else 1


if __name__ == "__main__":
    sys.exit(main())
