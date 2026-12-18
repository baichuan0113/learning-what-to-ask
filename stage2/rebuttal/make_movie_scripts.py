#!/usr/bin/env python
"""Render per-config movie sbatch scripts from the generic rebuttal_{train,eval}_movie.sbatch templates (2026-11-10).

The movie bundle's preflights check the Slurm script TEXT: the training preflight wants a script that names its config and is
reachable through a symlink in ~/paper_distilliation/scripts/; the evaluation preflight wants --gres=gpu:(conditions x
runtime.gpus_per_condition), a literal GPC=<n>, every condition name, --shard / --mode smoke|full|finalize and the compare step
in the (non-comment) body.  So each movie job gets its own concrete script under stage2/rebuttal/scripts/generated/ with the
CFG / VARIANT / SHARDS / GPC values baked in, plus a symlink in ~/paper_distilliation/scripts/.

    python stage2/rebuttal/make_movie_scripts.py
"""
from __future__ import annotations

import os
import sys

import yaml

REB = "/path/to/REPO_ROOT/stage2/rebuttal"
GEN = os.path.join(REB, "scripts", "generated")
LINKS = "/path/to/REPO_ROOT/scripts"
BUNDLE = "/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie"


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path) and open(path).read() == text:
        print(f"unchanged {path}")
    else:
        with open(path, "w") as f:
            f.write(text)
        os.chmod(path, 0o755)
        print(f"wrote {path}")
    link = os.path.join(LINKS, os.path.basename(path))
    if os.path.islink(link) or os.path.exists(link):
        os.remove(link)
    os.symlink(path, link)


def main():
    plan = yaml.safe_load(open(os.path.join(REB, "plan_movie.yaml")))
    train_tpl = open(os.path.join(REB, "scripts", "rebuttal_train_movie.sbatch")).read()
    eval_tpl = open(os.path.join(REB, "scripts", "rebuttal_eval_movie.sbatch")).read()
    scripts = {}
    for bb, P in plan.items():
        for t in P["trainings"]:
            rel = os.path.relpath(t["config"], BUNDLE)
            name = os.path.basename(t["config"]).replace(".yaml", "")
            sname = f"reb_train_movie_{name}.sbatch"
            s = train_tpl
            s = s.replace('#SBATCH --job-name=reb_train_movie\n', f'#SBATCH --job-name=reb_train_movie_{name}\n')
            s = s.replace(': "${CFG:?CFG=<training config, relative to the bundle>}"\n: "${VARIANT:?VARIANT=v1|v2}"\n',
                          f'CFG={rel}\nVARIANT={t["variant"]}\n')
            s = s.replace("SCRIPT=/path/to/REPO_ROOT/stage2/rebuttal/scripts/rebuttal_train_movie.sbatch",
                          f"SCRIPT={LINKS}/{sname}")
            assert rel in s and f"SCRIPT={LINKS}/{sname}" in s and "CFG=" in s
            write(os.path.join(GEN, sname), s)
            scripts[t["config"]] = os.path.join(GEN, sname)
        E = P.get("eval")
        if E:
            rel = os.path.relpath(E["config"], BUNDLE)
            name = os.path.basename(E["config"]).replace(".yaml", "")
            cfg = yaml.safe_load(open(E["config"]))
            conds, protos = cfg["conditions"], cfg["condition_protocols"]
            gpc = int(cfg["runtime"]["gpus_per_condition"])
            n_gpu = gpc * len(conds)
            heavy = [c for c in conds if protos[c] == "v2"]
            light = [c for c in conds if protos[c] != "v2"]
            per_heavy = (n_gpu - len(light)) // max(1, len(heavy))
            shards = ",".join([f"{c}:{per_heavy}" for c in heavy] + [f"{c}:1" for c in light])
            sname = f"reb_eval_movie_{name}.sbatch"
            s = eval_tpl
            s = s.replace('#SBATCH --job-name=reb_eval_movie\n', f'#SBATCH --job-name=reb_eval_movie_{name}\n')
            s = s.replace('#SBATCH --gres=gpu:8\n', f'#SBATCH --gres=gpu:{n_gpu}\n')
            s = s.replace(': "${CFG:?CFG=<evaluation config, relative to the bundle>}"\n: "${SHARDS:?SHARDS=cond:n,cond:n}"\n',
                          f'CFG={rel}\nSHARDS="{shards}"\nGPC={gpc}   # preflight shape: {len(conds)} conditions x GPC = gpu:{n_gpu}; the real shard split is SHARDS\n')
            s = s.replace("SCRIPT=/path/to/REPO_ROOT/stage2/rebuttal/scripts/rebuttal_eval_movie.sbatch",
                          f"SCRIPT={LINKS}/{sname}")
            assert all(c in s for c in conds) and f"--gres=gpu:{n_gpu}" in s and f"GPC={gpc}" in s
            write(os.path.join(GEN, sname), s)
            scripts[E["config"]] = os.path.join(GEN, sname)
    with open(os.path.join(REB, "scripts_movie.yaml"), "w") as f:
        yaml.safe_dump(scripts, f, width=200)
    print(f"wrote {os.path.join(REB, 'scripts_movie.yaml')} ({len(scripts)} scripts)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
