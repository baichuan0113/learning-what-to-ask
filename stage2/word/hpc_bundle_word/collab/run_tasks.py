"""Minimal GPU task scheduler for one Slurm allocation: runs shell commands that each need N GPUs, greedily over the GPUs
visible to the job (CUDA_VISIBLE_DEVICES or nvidia-smi), in list order, as GPUs free up.  Exit code 1 if any task fails
(the remaining tasks still finish).  Used by the two collaborator jobs so they adapt to 2, 4 or 8 GPUs.

    python collab/run_tasks.py tasks.json          # [{"name": ..., "cmd": "...", "gpus": 1, "log": "path"}]
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time


def visible_gpus() -> list:
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env:
        return [x.strip() for x in env.split(",") if x.strip()]
    try:
        out = subprocess.check_output(["nvidia-smi", "-L"], text=True)
        return [str(i) for i in range(len([l for l in out.splitlines() if l.startswith("GPU")]))]
    except Exception:  # noqa: BLE001
        return []


def main(argv=None) -> int:
    path = (argv or sys.argv[1:])[0]
    tasks = json.load(open(path))
    gpus = visible_gpus()
    if not gpus:
        print("run_tasks: no GPUs visible", flush=True)
        return 1
    print(f"run_tasks: {len(tasks)} tasks on GPUs {gpus}", flush=True)
    free = list(gpus)
    pending = list(tasks)
    running = []            # (task, popen, gpu list, t0)
    failed = []
    t_start = time.time()
    while pending or running:
        launched = False
        for t in list(pending):
            n = int(t.get("gpus", 1))
            if n > len(gpus):
                print(f"run_tasks: task {t['name']} needs {n} GPUs, only {len(gpus)} visible -> FAIL", flush=True)
                failed.append(t["name"])
                pending.remove(t)
                continue
            if n <= len(free):
                mine, free = free[:n], free[n:]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(mine))
                os.makedirs(os.path.dirname(os.path.abspath(t["log"])), exist_ok=True)
                lf = open(t["log"], "a")
                p = subprocess.Popen(t["cmd"], shell=True, env=env, stdout=lf, stderr=subprocess.STDOUT, cwd=t.get("cwd") or None)
                running.append((t, p, mine, time.time(), lf))
                pending.remove(t)
                launched = True
                print(f"[{time.strftime('%H:%M:%S')}] start {t['name']} on GPU(s) {mine} -> {t['log']}", flush=True)
        for item in list(running):
            t, p, mine, t0, lf = item
            rc = p.poll()
            if rc is not None:
                lf.close()
                running.remove(item)
                free.extend(mine)
                status = "ok" if rc == 0 else f"FAILED rc={rc}"
                print(f"[{time.strftime('%H:%M:%S')}] done  {t['name']} {status} ({(time.time() - t0) / 60:.1f} min)", flush=True)
                if rc != 0:
                    failed.append(t["name"])
        if not launched:
            time.sleep(5)
    print(f"run_tasks: finished in {(time.time() - t_start) / 60:.1f} min; failed: {failed or 'none'}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
