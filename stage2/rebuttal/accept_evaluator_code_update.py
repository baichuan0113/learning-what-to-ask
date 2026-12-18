#!/usr/bin/env python
"""Accept an EVALUATOR-CODE change in an existing circuit evaluation output dir (2026-11-10, rebuttal).

evaluate_official_circuit.py records sha256 of its own source (frozen_input_hashes.json -> code_sha256) when an output dir is
created and refuses to resume if anything differs.  The 2026-11-10 patches (position-based sharding; diff-listing error
message) changed that hash after the three rebuttal output dirs existed.  This script updates ONLY the allow-listed
code_sha256 entries and records old/new values + reason + the episodes already on disk in
<output_dir>/frozen_input_hashes_updates.json.  Any other difference is reported and refused.  File edits only (login-node safe).

    python stage2/rebuttal/accept_evaluator_code_update.py --reason "..." [--apply]
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import sys

BUNDLE = "/path/to/REPO_ROOT/stage2/circuit/hpc_bundle"
HERE = os.path.join(BUNDLE, "evaluation", "official_v2")
ALLOW = ("evaluate_official_circuit.py", "compare_multi_conditions.py")
DIRS = sorted(glob.glob(os.path.join(BUNDLE, "outputs", "stage2_circuit", "eval_rebuttal_official100_*")))


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reason", required=True)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    rc = 0
    for d in DIRS:
        fp = os.path.join(d, "frozen_input_hashes.json")
        if not os.path.exists(fp):
            print(f"{os.path.basename(d)}: no frozen_input_hashes.json (fresh dir) -> nothing to do")
            continue
        stored = json.load(open(fp))
        current = {f: sha256_file(os.path.join(HERE, f)) for f in stored["code_sha256"]}
        diff = {f: (stored["code_sha256"][f], current[f]) for f in current if current[f] != stored["code_sha256"][f]}
        other = {}
        for grp, base in (("frozen_v1_evaluator_code_sha256", os.path.join(BUNDLE, "evaluation", "official")),
                          ("reused_frozen_code_sha256", BUNDLE)):
            for f, h in stored.get(grp, {}).items():
                p = os.path.join(base, f)
                if os.path.exists(p) and sha256_file(p) != h:
                    other[f"{grp}.{f}"] = h
        for c, s in stored.get("students", {}).items():
            for key, fn in (("adapter_model_sha256", "adapter_model.safetensors"), ("adapter_config_sha256", "adapter_config.json")):
                if sha256_file(os.path.join(s["adapter_path"], fn)) != s[key]:
                    other[f"students.{c}.{key}"] = s[key]
        if sha256_file(stored["official_manifest_path"]) != stored["official_manifest_file_sha256"]:
            other["official_manifest_file_sha256"] = stored["official_manifest_file_sha256"]
        episodes = {c: len(glob.glob(os.path.join(d, c, "episodes", "row_*.json"))) for c in stored["conditions"]}
        finalized = [c for c in stored["conditions"] if os.path.exists(os.path.join(d, c, "metrics.json"))]
        print(f"{os.path.basename(d)}: episodes_on_disk={episodes} finalized={finalized}")
        if other:
            print(f"  REFUSED: non-code differences {sorted(other)}"); rc = 2; continue
        if not diff:
            print("  code_sha256 up to date"); continue
        bad = [f for f in diff if f not in ALLOW]
        if bad:
            print(f"  REFUSED: code changes outside the allow-list {ALLOW}: {bad}"); rc = 2; continue
        for f, (o, n) in diff.items():
            print(f"  code_sha256.{f}: {o[:16]} -> {n[:16]}")
        if not args.apply:
            print("  (dry run; pass --apply)"); continue
        rec = {"when": dt.datetime.now().isoformat(timespec="seconds"), "reason": args.reason,
               "changed": {f: {"old": o, "new": n} for f, (o, n) in diff.items()},
               "episodes_on_disk_at_update": episodes, "finalized_at_update": finalized}
        up = os.path.join(d, "frozen_input_hashes_updates.json")
        hist = json.load(open(up)) if os.path.exists(up) else []
        hist.append(rec)
        stored["code_sha256"].update({f: n for f, (o, n) in diff.items()})
        tmp = fp + ".tmp"
        with open(tmp, "w") as f:
            json.dump(stored, f, indent=1)
        os.replace(tmp, fp)
        with open(up, "w") as f:
            json.dump(hist, f, indent=1)
        print(f"  UPDATED {fp} (+ {os.path.basename(up)})")
    return rc


if __name__ == "__main__":
    sys.exit(main())
