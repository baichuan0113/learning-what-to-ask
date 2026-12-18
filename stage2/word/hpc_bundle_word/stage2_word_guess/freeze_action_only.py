"""Freeze the job-3 action-only SFT datasets (ELBO+Random / Exact Bayes+EIG, variant action_only): sha256 list + manifest
read by the training preflight of the two *_action_only configs added for job 3.  The v1 freeze (word_pre_job_d_v1) must
verify first; its list and manifest are included so the new data is pinned to the v1 traces it was compiled from.
The frozen name keeps the substring "word_pre_job_d_v1" on purpose: the training preflight requires it for every v1-family
(max_seq_length 2048 / smoke 256 tokens) config.

    python stage2_word_guess/freeze_action_only.py             # writes data/word_guess_stage2/frozen/word_pre_job_d_v1_action_only_{sha256.txt,manifest.json}
    python stage2_word_guess/freeze_action_only.py --verify    # exit 0 iff every listed file still matches
    python stage2_word_guess/freeze_action_only.py --force     # re-freeze over an existing (mismatching) freeze -- only after inspecting why
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from common import BUNDLE, FROZEN_DIR, SFT_DIR, relpath, sha256_file, write_json_atomic, write_text_atomic  # noqa: E402
from compile_sft import COMPILER_VERSION, SFT_SCHEMA_VERSION, SFT_SPLITS  # noqa: E402  (frozen v1 compiler, import only)
from compile_sft_action_only import DATASETS_AO, QC_NAME  # noqa: E402
from freeze import MANIFEST_PATH as V1_MANIFEST_PATH, SHA_PATH as V1_SHA_PATH, verify as verify_v1  # noqa: E402
from sft_format import template_info  # noqa: E402

FROZEN_NAME_AO = "word_pre_job_d_v1_action_only"
SHA_PATH_AO = os.path.join(FROZEN_DIR, f"{FROZEN_NAME_AO}_sha256.txt")
MANIFEST_PATH_AO = os.path.join(FROZEN_DIR, f"{FROZEN_NAME_AO}_manifest.json")
CODE_FILES_AO = ("compile_sft_action_only.py", "freeze_action_only.py", "run_action_only_compile.py")


def frozen_files_ao() -> list:
    files = []
    for _t, _v, name in DATASETS_AO:
        files += [os.path.join(SFT_DIR, name, f"{split}.jsonl") for split in SFT_SPLITS] + [os.path.join(SFT_DIR, name, "manifest.json")]
    files += [os.path.join(SFT_DIR, QC_NAME)]
    files += [os.path.join(HERE, f) for f in CODE_FILES_AO]
    files += [V1_SHA_PATH, V1_MANIFEST_PATH]
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        raise RuntimeError(f"STOP: cannot freeze {FROZEN_NAME_AO}, missing {[relpath(m) for m in missing[:5]]}")
    return files


def freeze() -> dict:
    v1 = verify_v1()
    if not v1["ok"]:
        raise RuntimeError(f"STOP: the v1 freeze does not verify: {v1['bad'][:5]}")
    qc_path = os.path.join(SFT_DIR, QC_NAME)
    if not os.path.exists(qc_path):
        raise RuntimeError(f"STOP: {relpath(qc_path)} missing; run compile_sft_action_only.py --compile --validate first (nothing frozen)")
    qc = json.load(open(qc_path))
    if qc.get("status") != "PASS":
        raise RuntimeError(f"STOP: action-only SFT QC ({QC_NAME}) is not PASS; nothing frozen")
    if set(qc.get("datasets", {})) != {name for _t, _v, name in DATASETS_AO}:
        raise RuntimeError(f"STOP: {QC_NAME} covers {sorted(qc.get('datasets', {}))}, expected {sorted(n for _t, _v, n in DATASETS_AO)}")
    files = frozen_files_ao()
    lines = [f"{sha256_file(f)}  {relpath(f)}" for f in files]
    write_text_atomic(SHA_PATH_AO, "\n".join(lines) + "\n")
    tpl = template_info()
    v1_man = json.load(open(V1_MANIFEST_PATH))
    man = {"frozen_name": FROZEN_NAME_AO, "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "n_files": len(files), "sha256_list": relpath(SHA_PATH_AO), "prompt_template_sha256": tpl["template_sha256"],
           "instruction_file_sha256": tpl["instruction_file_sha256"], "sft_schema": SFT_SCHEMA_VERSION, "compiler_version": COMPILER_VERSION,
           "master_trace_schema": v1_man.get("master_trace_schema"), "v1_frozen_manifest_sha256": sha256_file(V1_MANIFEST_PATH),
           "v1_frozen_files_verified": v1["n_files"], "datasets": [name for _t, _v, name in DATASETS_AO], "variant": "action_only",
           "qc_status": qc["status"]}
    write_json_atomic(MANIFEST_PATH_AO, man)
    return man


def verify(sha_path: str = SHA_PATH_AO) -> dict:
    if not os.path.exists(sha_path):
        return {"ok": False, "n_files": 0, "bad": [f"<no {FROZEN_NAME_AO} freeze>"]}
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
    return {"ok": not bad, "n_files": n, "bad": bad}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", "--verify-only", action="store_true", dest="verify")
    ap.add_argument("--force", action="store_true", help="overwrite an existing freeze (never done implicitly)")
    args = ap.parse_args(argv)
    if args.verify:
        v = verify()
        print(f"frozen {FROZEN_NAME_AO}: {v['n_files']} files, {'OK' if v['ok'] else 'MISMATCH ' + str(v['bad'][:5])}")
        return 0 if v["ok"] else 1
    if os.path.exists(MANIFEST_PATH_AO) and not args.force:
        v = verify()
        print(f"frozen {FROZEN_NAME_AO} exists: {v['n_files']} files, {'OK' if v['ok'] else 'MISMATCH ' + str(v['bad'][:5]) + ' (re-freeze needs --force)'}")
        return 0 if v["ok"] else 1
    m = freeze()
    print(f"frozen {FROZEN_NAME_AO}: {m['n_files']} files; prompt template {m['prompt_template_sha256'][:16]}...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
