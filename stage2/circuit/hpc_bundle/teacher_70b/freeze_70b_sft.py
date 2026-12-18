"""Freeze/version/hash the 70B-teacher artifacts before student training (plan section 21).

    python teacher_70b/freeze_70b_sft.py --config teacher_70b/configs/llama31_70b_instruct_teacher.yaml

Writes data/circuit_decoding/frozen/circuit_70b_teacher_sft_v1_manifest.json and
_sha256.txt (``sha256sum -c`` format, paths relative to hpc_bundle/).  The
manifest carries the keys the frozen 8B trainer verifies (prompt_template_sha256,
master_trace_schema, sft_schema) plus bank hash, teacher model/revision, prompt
hash, decoding config, Master Trace / SFT / report hashes, code hashes and git
state.  Refuses to overwrite an existing version (a change must become v2).
"""

from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from common import (BUNDLE, SCHEMA_VERSION, SFT_COMPILER_VERSION, git_state, hf_snapshot_dir, load_config,  # noqa: E402
                    reports_dir, resolve, sft_file, sha256_file, trace_file, utc_now)
from master_trace_schema import bank_info, read_jsonl, write_json  # noqa: E402
from sft_format import SFT_SCHEMA_VERSION, load_prompts  # noqa: E402

REUSED_FROZEN_CODE = ["circuit_validation.py", "circuit_hypotheses.py", "bank_adapter.py", "sft_format.py",
                      "master_trace_schema.py", "evaluation/interactive_environment.py",
                      "evaluation/exact_eig_diagnostics.py", "training/assistant_masking.py", "training/dataset.py",
                      "training/train_sft.py"]
TEACHER_CODE = ["teacher_70b/common.py", "teacher_70b/structured_decoding.py", "teacher_70b/teacher_backends.py",
                "teacher_70b/legal_logits_processor.py",
                "teacher_70b/generate_70b_master_traces.py", "teacher_70b/validate_70b_master_traces.py",
                "teacher_70b/report_70b_teacher.py", "teacher_70b/compile_70b_sft.py",
                "teacher_70b/validate_70b_sft.py", "teacher_70b/freeze_70b_sft.py"]


def _entry(path: str, count_rows: bool = False) -> dict:
    e = {"path": os.path.relpath(path, BUNDLE), "sha256": sha256_file(path), "bytes": os.path.getsize(path)}
    if count_rows:
        e["rows"] = len(read_jsonl(path))
    return e


def build_manifest(cfg: dict) -> dict:
    prompts = load_prompts()
    bank = bank_info(resolve(cfg["bank"]))
    assert bank["bank_manifest_hash"] == cfg["expected_bank_manifest_sha256"]
    assert prompts["template_sha256"] == cfg["expected_prompt_template_sha256"]
    tdir = os.path.join(resolve(cfg["sft_dir"]), cfg["teacher_name"])
    rdir = reports_dir(cfg)
    m = {"version": cfg["frozen_version"], "created_utc": utc_now(), "execution_root": BUNDLE,
         "master_trace_schema": SCHEMA_VERSION, "sft_schema": SFT_SCHEMA_VERSION, "sft_compiler": SFT_COMPILER_VERSION,
         "prompt_template_sha256": prompts["template_sha256"],
         "teacher": {"name": cfg["teacher_name"], "model": cfg["teacher_model"], "revision": cfg["teacher_revision"],
                     "seed": cfg["teacher_seed"], "snapshot_dir": hf_snapshot_dir(cfg["teacher_model"], cfg["teacher_revision"]),
                     "engine": cfg["engine"], "decoding": cfg["decoding"]},
         "teacher_config": _entry(cfg["_config_path"]),
         "active_bank": bank, "episode_bank_hash": bank["bank_manifest_hash"],
         "official_test_manifest": _entry(resolve(cfg["official_manifest"])),
         "prompts": [_entry(prompts["instruction_path"]), _entry(prompts["last_turn_path"])],
         "bank_files": [_entry(os.path.join(resolve(cfg["bank"]), f), True) for f in ("train.jsonl", "val.jsonl")]
                       + [_entry(os.path.join(resolve(cfg["bank"]), "bank_manifest.json"))],
         "master_traces": {s: _entry(trace_file(cfg, s), True) for s in cfg["splits"]},
         "sft": {s: _entry(sft_file(cfg, s), True) for s in cfg["splits"]},
         "reports": [], "reused_frozen_code": [], "teacher_code": [], "code_state": git_state()}
    m["sft"]["stats"] = _entry(os.path.join(tdir, "stats.json"))
    for p in [os.path.join(tdir, "sft_qc.json"), os.path.join(tdir, "report.md"),
              os.path.join(rdir, "master_trace_70b_qc.json"), os.path.join(rdir, "master_trace_70b_report.json"),
              os.path.join(rdir, "master_trace_70b_report.md"),
              os.path.join(resolve(cfg["traces_dir"]), "smoke", "smoke_report.json")]:
        if os.path.exists(p):
            m["reports"].append(_entry(p))
    for f in REUSED_FROZEN_CODE:
        m["reused_frozen_code"].append(_entry(os.path.join(BUNDLE, f)))
    for f in TEACHER_CODE:
        m["teacher_code"].append(_entry(os.path.join(BUNDLE, f)))
    m["job_s70_ready_paths"] = {s: os.path.abspath(sft_file(cfg, s)) for s in cfg["splits"]}
    return m


def all_entries(m: dict):
    yield m["teacher_config"]
    yield m["official_test_manifest"]
    yield from m["prompts"]
    yield from m["bank_files"]
    yield from m["master_traces"].values()
    yield from m["sft"].values()
    yield from m["reports"]
    yield from m["reused_frozen_code"]
    yield from m["teacher_code"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    fdir = resolve(cfg["frozen_dir"])
    out_json = os.path.join(fdir, f"{cfg['frozen_version']}_manifest.json")
    out_txt = os.path.join(fdir, f"{cfg['frozen_version']}_sha256.txt")
    if (os.path.exists(out_json) or os.path.exists(out_txt)) and not args.force:
        print(f"refusing to overwrite frozen {cfg['frozen_version']} ({out_json}); bump frozen_version (or --force)")
        return 3
    m = build_manifest(cfg)
    write_json(out_json, m)
    with open(out_txt, "w") as f:
        for e in all_entries(m):
            f.write(f"{e['sha256']}  {e['path']}\n")
    n = sum(1 for _ in all_entries(m))
    print(f"frozen {cfg['frozen_version']}: {n} files hashed -> {out_json}, {out_txt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
