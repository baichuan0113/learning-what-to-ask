"""Freeze the v2 SFT inputs: data/movie_recommendation/frozen/movie_v2_sft_{manifest.json,sha256.txt}
(v2 plan section 5, Job M-C2).  Covers prompts_v2/, the v2 code (sft_format_v2, compile/validate v2, this file),
the compiled SFT files of every variant/teacher/split, their QC files, and records the v1 pre-Job-D manifest hash
(the traces are frozen there).  The manifest carries the keys the trainer reads (prompt_template_sha256,
master_trace_schema, sft_schema).

    MTP_OFFLINE=1 python freeze_v2.py --sft-dirs data/movie_recommendation/sft/movie_sft_v2[,...movie_sft_v2a]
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

from master_trace_schema import SCHEMA_VERSION as TRACE_SCHEMA, sha256_file, write_json  # noqa: E402
from sft_format_v2 import SFT_SCHEMA_VERSION_V2, load_prompts_v2  # noqa: E402

CODE = ["sft_format_v2.py", "compile_sft_dataset_v2.py", "validate_sft_dataset_v2.py", "report_sft_dataset_v2.py", "freeze_v2.py",
        "prompts_v2/movie_recommendation_instruction.txt", "prompts_v2/movie_recommendation_last_turn_prompt.txt"]
V1_MANIFEST = "data/movie_recommendation/frozen/movie_pre_job_d_v1_manifest.json"
V1_SHA = "data/movie_recommendation/frozen/movie_pre_job_d_v1_sha256.txt"


def entry(rel: str) -> dict:
    p = os.path.join(HERE, rel)
    return {"path": rel, "sha256": sha256_file(p), "bytes": os.path.getsize(p)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-dirs", required=True, dest="sft_dirs", help="comma-separated, relative to the bundle")
    ap.add_argument("--version", default="v2")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    fdir = os.path.join(HERE, "data", "movie_recommendation", "frozen")
    out_json = os.path.join(fdir, f"movie_{args.version}_sft_manifest.json")
    out_txt = os.path.join(fdir, f"movie_{args.version}_sft_sha256.txt")
    if os.path.exists(out_txt) and not args.force:
        raise SystemExit(f"STOP: {out_txt} exists (frozen); use --force only on explicit human request")
    prompts = load_prompts_v2()
    files = [entry(c) for c in CODE]
    sft = {}
    qc = {}
    for d in args.sft_dirs.split(","):
        d = d.strip().rstrip("/")
        for teacher in sorted(os.listdir(os.path.join(HERE, d))):
            tdir = os.path.join(HERE, d, teacher)
            if not os.path.isdir(tdir):
                continue
            for split in ("train", "val"):
                rel = os.path.join(d, teacher, f"{split}.jsonl")
                if os.path.exists(os.path.join(HERE, rel)):
                    e = entry(rel)
                    with open(os.path.join(HERE, rel)) as f:
                        e["rows"] = sum(1 for l in f if l.strip())
                    sft[f"{os.path.basename(d)}/{split}/{teacher}"] = e
        for fn in ("sft_qc.json", "compile_summary.json", "report.md", "sft_stats.json"):
            rel = os.path.join(d, fn)
            if os.path.exists(os.path.join(HERE, rel)):
                qc[f"{os.path.basename(d)}/{fn}"] = entry(rel)
    if not sft:
        raise SystemExit("STOP: no SFT files found")
    m = {"version": args.version, "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
         "execution_root": HERE, "master_trace_schema": TRACE_SCHEMA, "sft_schema": SFT_SCHEMA_VERSION_V2,
         "protocol": "v2", "prompt_template_sha256": prompts["template_sha256"],
         "prompts": [entry(c) for c in CODE if c.startswith("prompts_v2/")], "code": files, "sft": sft, "qc": qc,
         "pre_job_d_v1_manifest": entry(V1_MANIFEST), "pre_job_d_v1_sha256_list": entry(V1_SHA)}
    write_json(out_json, m)
    with open(out_txt, "w") as f:
        for e in files + list(sft.values()) + list(qc.values()) + [m["pre_job_d_v1_manifest"], m["pre_job_d_v1_sha256_list"]]:
            f.write(f"{e['sha256']}  {e['path']}\n")
    n = len(files) + len(sft) + len(qc) + 2
    print(f"frozen {args.version}: {n} files -> {out_txt}; prompt template sha256 {prompts['template_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
