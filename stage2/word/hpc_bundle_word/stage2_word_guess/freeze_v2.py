"""Freeze the v2 SFT datasets (letter-level scratchpad): sha256 list + manifest read by the training preflight of every
*_v2 config.  The v1 freeze (word_pre_job_d_v1) must verify first; its list and manifest are included in the v2 list so
the v2 data is pinned to the v1 traces it was compiled from.

    python stage2_word_guess/freeze_v2.py             # writes data/word_guess_stage2/frozen/word_sft_v2_{sha256.txt,manifest.json}
    python stage2_word_guess/freeze_v2.py --verify-only
"""

from __future__ import annotations

import argparse
import datetime
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from common import BUNDLE, FROZEN_DIR, relpath, sha256_file, write_json_atomic, write_text_atomic  # noqa: E402
from compile_sft_v2 import DATASETS_V2, SFT_DIR_V2  # noqa: E402
from freeze import MANIFEST_PATH as V1_MANIFEST_PATH, SHA_PATH as V1_SHA_PATH, verify as verify_v1  # noqa: E402
from sft_format import template_info  # noqa: E402
from sft_format_v2 import COMPILER_VERSION_V2, SFT_SCHEMA_VERSION_V2  # noqa: E402

FROZEN_NAME_V2 = "word_sft_v2"
SHA_PATH_V2 = os.path.join(FROZEN_DIR, f"{FROZEN_NAME_V2}_sha256.txt")
MANIFEST_PATH_V2 = os.path.join(FROZEN_DIR, f"{FROZEN_NAME_V2}_manifest.json")
CODE_FILES_V2 = ("sft_format_v2.py", "compile_sft_v2.py", "freeze_v2.py")


def frozen_files_v2() -> list:
    files = []
    for _t, _v, name in DATASETS_V2:
        files += sorted(glob.glob(os.path.join(SFT_DIR_V2, name, "*.jsonl"))) + [os.path.join(SFT_DIR_V2, name, "manifest.json")]
    files += [os.path.join(SFT_DIR_V2, "qc.json")]
    files += [os.path.join(HERE, f) for f in CODE_FILES_V2]
    files += [V1_SHA_PATH, V1_MANIFEST_PATH]
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        raise RuntimeError(f"STOP: cannot freeze v2, missing {missing[:3]}")
    return files


def freeze() -> dict:
    v1 = verify_v1()
    if not v1["ok"]:
        raise RuntimeError(f"STOP: the v1 freeze does not verify: {v1['bad'][:5]}")
    qc = json.load(open(os.path.join(SFT_DIR_V2, "qc.json")))
    if qc.get("status") != "PASS":
        raise RuntimeError("STOP: v2 SFT QC is not PASS; nothing frozen")
    files = frozen_files_v2()
    lines = [f"{sha256_file(f)}  {relpath(f)}" for f in files]
    write_text_atomic(SHA_PATH_V2, "\n".join(lines) + "\n")
    tpl = template_info()
    man = {"frozen_name": FROZEN_NAME_V2, "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "n_files": len(files), "sha256_list": relpath(SHA_PATH_V2), "prompt_template_sha256": tpl["template_sha256"],
           "instruction_file_sha256": tpl["instruction_file_sha256"], "sft_schema": SFT_SCHEMA_VERSION_V2, "compiler_version": COMPILER_VERSION_V2,
           "v1_frozen_manifest_sha256": sha256_file(V1_MANIFEST_PATH), "v1_frozen_files_verified": v1["n_files"],
           "master_trace_schema": json.load(open(V1_MANIFEST_PATH)).get("master_trace_schema")}
    write_json_atomic(MANIFEST_PATH_V2, man)
    return man


def verify(sha_path: str = SHA_PATH_V2) -> dict:
    if not os.path.exists(sha_path):
        return {"ok": False, "n_files": 0, "bad": ["<no v2 freeze>"]}
    bad, n = [], 0
    for line in open(sha_path):
        if not line.strip():
            continue
        digest, rel = line.rstrip("\n").split("  ", 1)
        n += 1
        p = os.path.join(BUNDLE, rel)
        if not os.path.exists(p) or sha256_file(p) != digest:
            bad.append(rel)
    return {"ok": not bad, "n_files": n, "bad": bad}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true", dest="verify_only")
    args = ap.parse_args(argv)
    if args.verify_only:
        v = verify()
        print(f"frozen {FROZEN_NAME_V2}: {v['n_files']} files, {'OK' if v['ok'] else 'MISMATCH ' + str(v['bad'][:5])}")
        return 0 if v["ok"] else 1
    if os.path.exists(MANIFEST_PATH_V2) and verify()["ok"]:
        v = verify()
        print(f"frozen {FROZEN_NAME_V2} exists: {v['n_files']} files, OK")
        return 0
    m = freeze()
    print(f"frozen {FROZEN_NAME_V2}: {m['n_files']} files; prompt template {m['prompt_template_sha256'][:16]}...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
