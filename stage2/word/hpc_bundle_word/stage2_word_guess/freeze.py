"""Freeze v1: sha256 list + manifest of every artefact a later job reads (hard rule 2).

    python stage2_word_guess/freeze.py            # writes data/word_guess_stage2/frozen/word_pre_job_d_v1_{sha256.txt,manifest.json}
    python stage2_word_guess/freeze.py --verify   # exit 0 iff every listed file still matches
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
from common import (BANK_DIR, BUNDLE, FROZEN_DIR, OFFICIAL_MANIFEST, SFT_DIR, STAGE1_DIR, STAGE2_DATA_DIR, TRACES_DIR,  # noqa: E402
                    relpath, sha256_file, write_json_atomic, write_text_atomic)
from sft_format import SFT_SCHEMA_VERSION, template_info  # noqa: E402
from teacher_adapter import TRACE_SCHEMA  # noqa: E402

FROZEN_NAME = "word_pre_job_d_v1"
SHA_PATH = os.path.join(FROZEN_DIR, f"{FROZEN_NAME}_sha256.txt")
MANIFEST_PATH = os.path.join(FROZEN_DIR, f"{FROZEN_NAME}_manifest.json")
STAGE2_CODE = ("common.py", "word_pool.py", "episode_bank.py", "teacher_adapter.py", "stage1_regression.py", "master_traces.py",
               "sft_format.py", "compile_sft.py", "freeze.py")
STAGE1_CODE = ("feedback.py", "env.py", "beliefs.py", "eig.py", "policies.py", "data.py", "run_eval.py")


def frozen_files() -> list:
    files = [os.path.join(BUNDLE, "prompts", "word_guess_instruction.txt"), OFFICIAL_MANIFEST,
             os.path.join(STAGE2_DATA_DIR, "word_pool", "pool.json"), os.path.join(BANK_DIR, "bank.jsonl"), os.path.join(BANK_DIR, "manifest.json")]
    files += sorted(glob.glob(os.path.join(TRACES_DIR, "*", "*.jsonl"))) + sorted(glob.glob(os.path.join(TRACES_DIR, "*", "manifest.json")))
    files += [os.path.join(TRACES_DIR, "qc.json")]
    files += sorted(glob.glob(os.path.join(SFT_DIR, "*", "*.jsonl"))) + sorted(glob.glob(os.path.join(SFT_DIR, "*", "manifest.json")))
    files += [os.path.join(SFT_DIR, "qc.json")]
    files += [os.path.join(HERE, f) for f in STAGE2_CODE] + [os.path.join(STAGE1_DIR, f) for f in STAGE1_CODE]
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        raise RuntimeError(f"STOP: cannot freeze, missing {missing[:5]}")
    return files


def freeze() -> dict:
    files = frozen_files()
    lines = [f"{sha256_file(f)}  {relpath(f)}" for f in files]
    write_text_atomic(SHA_PATH, "\n".join(lines) + "\n")
    tpl = template_info()
    bank_man = json.load(open(os.path.join(BANK_DIR, "manifest.json")))
    man = {"frozen_name": FROZEN_NAME, "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "n_files": len(files), "sha256_list": relpath(SHA_PATH), "prompt_template_sha256": tpl["template_sha256"],
           "instruction_file_sha256": tpl["instruction_file_sha256"], "master_trace_schema": TRACE_SCHEMA, "sft_schema": SFT_SCHEMA_VERSION,
           "bank_rows_sha256": bank_man["rows_sha256"], "bank_seed": bank_man["seed"], "pool_sha256": bank_man["pool_sha256"],
           "official_manifest_file_sha256": sha256_file(OFFICIAL_MANIFEST)}
    write_json_atomic(MANIFEST_PATH, man)
    return man


def verify(sha_path: str = SHA_PATH) -> dict:
    bad, n = [], 0
    with open(sha_path) as f:
        for line in f:
            if not line.strip():
                continue
            digest, rel = line.rstrip("\n").split("  ", 1)
            n += 1
            p = os.path.join(BUNDLE, rel)
            if not os.path.exists(p) or sha256_file(p) != digest:
                bad.append(rel)
    return {"n_files": n, "bad": bad, "ok": not bad}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    if args.verify:
        v = verify()
        print(f"frozen {FROZEN_NAME}: {v['n_files']} files, {'OK' if v['ok'] else 'MISMATCH ' + str(v['bad'][:5])}")
        return 0 if v["ok"] else 1
    if os.path.exists(MANIFEST_PATH) and not args.force:
        v = verify()
        print(f"frozen {FROZEN_NAME} exists: {v['n_files']} files, {'OK' if v['ok'] else 'MISMATCH ' + str(v['bad'][:5])}")
        return 0 if v["ok"] else 1
    m = freeze()
    print(f"frozen {FROZEN_NAME}: {m['n_files']} files; prompt template {m['prompt_template_sha256'][:16]}...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
