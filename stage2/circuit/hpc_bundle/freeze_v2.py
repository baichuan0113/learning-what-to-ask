"""Freeze the v2 (belief-scratchpad) circuit SFT inputs: data/circuit_decoding/frozen/circuit_sft_v2_{manifest.json,sha256.txt}.

Covers prompts_v2/, the v2 code (sft_format_v2, belief_replay, compile/validate/freeze v2, the training wrappers),
the compiled v2 SFT files of every teacher/split with their stats/QC/summary, the frozen teacher source (already in
the v1 list) and the v1 manifest + sha list (the traces are frozen there).  The manifest carries the keys the trainer
reads (prompt_template_sha256, master_trace_schema, sft_schema).  Refuses to overwrite an existing v2 freeze.

    MTP_OFFLINE=1 python freeze_v2.py --sft-dir data/circuit_decoding/sft/circuit_sft_v2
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

from master_trace_schema import SCHEMA_VERSION as TRACE_SCHEMA, TEACHERS, read_jsonl, sha256_file, write_json  # noqa: E402
from sft_format_v2 import COMPILER_VERSION_V2, SFT_SCHEMA_VERSION_V2, load_prompts_v2  # noqa: E402

CODE = ["sft_format_v2.py", "belief_replay.py", "compile_sft_dataset_v2.py", "validate_sft_dataset_v2.py", "freeze_v2.py",
        "training/train_sft_v2.py", "training/validate_training_setup_v2.py", "training/post_train_checks_v2.py",
        "prompts_v2/circuit_decoding_instruction.txt", "prompts_v2/circuit_decoding_last_turn_prompt.txt",
        "circuit_validation.py", "circuit_hypotheses.py", "sft_format.py"]
V1_MANIFEST = "data/circuit_decoding/frozen/circuit_pre_job_d_v1_manifest.json"
V1_SHA = "data/circuit_decoding/frozen/circuit_pre_job_d_v1_sha256.txt"
VERSION = "circuit_sft_v2"


def entry(rel: str, count_rows: bool = False) -> dict:
    p = os.path.join(HERE, rel)
    e = {"path": rel, "sha256": sha256_file(p), "bytes": os.path.getsize(p)}
    if count_rows:
        e["rows"] = len(read_jsonl(p))
    return e


def verify(sha_path: str) -> dict:
    bad, n = [], 0
    for line in open(sha_path):
        if not line.strip():
            continue
        digest, rel = line.rstrip("\n").split("  ", 1)
        n += 1
        p = os.path.join(HERE, rel)
        if not os.path.exists(p) or sha256_file(p) != digest:
            bad.append(rel)
    return {"n_files": n, "bad": bad, "ok": not bad}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-dir", required=True, dest="sft_dir", help="relative to the bundle")
    ap.add_argument("--teachers", default=",".join(TEACHERS))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args(argv)
    fdir = os.path.join(HERE, "data", "circuit_decoding", "frozen")
    out_json = os.path.join(fdir, f"{VERSION}_manifest.json")
    out_txt = os.path.join(fdir, f"{VERSION}_sha256.txt")
    if args.verify:
        v = verify(out_txt)
        print(f"frozen {VERSION}: {v['n_files']} files, {'OK' if v['ok'] else 'MISMATCH ' + str(v['bad'][:5])}")
        return 0 if v["ok"] else 1
    if (os.path.exists(out_txt) or os.path.exists(out_json)) and not args.force:
        raise SystemExit(f"STOP: {out_txt} exists (frozen); use --force only on explicit human request")
    v1 = verify(os.path.join(HERE, V1_SHA))
    if not v1["ok"]:
        raise SystemExit(f"STOP: the v1 freeze does not verify: {v1['bad'][:5]}")
    sft_dir = args.sft_dir.rstrip("/")
    qc = json.load(open(os.path.join(HERE, sft_dir, "sft_qc_v2.json")))
    if qc.get("status") != "PASS":
        raise SystemExit("STOP: v2 SFT QC is not PASS; nothing frozen")
    prompts = load_prompts_v2()
    files = [entry(c) for c in CODE]
    sft = {}
    for teacher in args.teachers.split(","):
        for split in ("train", "val"):
            sft[f"{teacher}/{split}"] = entry(os.path.join(sft_dir, teacher, f"{split}.jsonl"), count_rows=True)
        sft[f"{teacher}/stats"] = entry(os.path.join(sft_dir, teacher, "stats.json"))
    reports = [entry(os.path.join(sft_dir, "sft_qc_v2.json")), entry(os.path.join(sft_dir, "report_v2.md")),
               entry(os.path.join(sft_dir, "compile_summary.json"))]
    v1_entries = [entry(V1_MANIFEST), entry(V1_SHA)]
    man = {"version": VERSION, "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "execution_root": HERE, "master_trace_schema": TRACE_SCHEMA, "sft_schema": SFT_SCHEMA_VERSION_V2,
           "sft_compiler": COMPILER_VERSION_V2, "prompt_template_sha256": prompts["template_sha256"],
           "prompts": {"instruction_sha256": prompts["instruction_sha256"], "last_turn_sha256": prompts["last_turn_sha256"]},
           "v1_frozen_manifest_sha256": sha256_file(os.path.join(HERE, V1_MANIFEST)), "v1_frozen_files_verified": v1["n_files"],
           "code": files, "sft": sft, "reports": reports, "v1_freeze": v1_entries,
           "job_ready_paths": {k: os.path.join(HERE, e["path"]) for k, e in sft.items() if not k.endswith("/stats")}}
    all_entries = files + list(sft.values()) + reports + v1_entries
    write_json(out_json, man)
    with open(out_txt, "w") as f:
        for e in all_entries:
            f.write(f"{e['sha256']}  {e['path']}\n")
    print(f"frozen {VERSION}: {len(all_entries)} files hashed -> {out_json}, {out_txt}; prompt v2 {prompts['template_sha256'][:16]}...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
