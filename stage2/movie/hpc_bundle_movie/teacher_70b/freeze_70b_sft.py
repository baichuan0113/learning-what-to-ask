"""Freeze/version/hash the 70B-teacher artifacts before student training (plan section 16.4).

    python teacher_70b/freeze_70b_sft.py --config teacher_70b/configs/llama31_70b_instruct_teacher.yaml

Writes data/movie_recommendation/frozen/movie_70b_teacher_sft_v1_{manifest.json,sha256.txt}
(``sha256sum -c`` format, paths relative to hpc_bundle_movie/).  Covers the teacher config,
the official manifest, the prompts, the bank files, the 70B Master Traces (train / val /
synthetic_test), the 70B SFT files + stats + compile summary, the QC / report files, the 70B
pipeline code, the reused frozen modules and the pre-Job-D v1 manifest + hash list (their
sha256 is recorded so the student job can verify the 70B SFT was built on the same frozen
inputs as the Bayesian SFT).  Refuses to overwrite an existing version (a change must become v2).
"""

from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from common import (BUNDLE, SCHEMA_VERSION, SFT_COMPILER_VERSION, frozen_manifest_path, frozen_sha256_path, git_state,  # noqa: E402
                    hf_snapshot_dir, load_config, reports_dir, resolve, sft_file, sft_teacher_dir, sha256_file, smoke_dir,
                    trace_file, utc_now)
from master_trace_schema import bank_info, read_jsonl, write_json  # noqa: E402
from sft_format import COMPILER_VERSION, SFT_SCHEMA_VERSION, load_prompts  # noqa: E402

REUSED_FROZEN_CODE = ["movie_task.py", "movie_environment.py", "sft_format.py", "master_trace_schema.py",
                      "particle_eig_diagnostics.py", "compile_sft_dataset.py", "validate_sft_dataset.py",
                      "validate_master_traces.py", "report_sft_dataset.py"]
TEACHER_CODE = ["teacher_70b/common.py", "teacher_70b/structured_decoding.py", "teacher_70b/teacher_backends.py",
                "teacher_70b/legal_logits_processor.py", "teacher_70b/generate_70b_master_traces.py",
                "teacher_70b/diagnose_70b_traces.py", "teacher_70b/validate_70b_master_traces.py",
                "teacher_70b/report_70b_teacher.py", "teacher_70b/compile_70b_sft.py", "teacher_70b/validate_70b_sft.py",
                "teacher_70b/freeze_70b_sft.py"]


def _entry(path: str, count_rows: bool = False) -> dict:
    e = {"path": os.path.relpath(path, BUNDLE), "sha256": sha256_file(path), "bytes": os.path.getsize(path)}
    if count_rows:
        e["rows"] = len(read_jsonl(path))
    return e


def build_manifest(cfg: dict) -> dict:
    prompts = load_prompts()
    bank_dir = resolve(cfg["bank"])
    bank = bank_info(bank_dir)
    exp = cfg.get("expected_bank_manifest_sha256")
    assert not exp or bank["bank_manifest_hash"] == exp, "bank manifest hash != expected"
    assert prompts["template_sha256"] == cfg["expected_prompt_template_sha256"], "prompt template hash != expected"
    tdir, rdir = sft_teacher_dir(cfg), reports_dir(cfg)
    m = {"version": cfg["frozen_version"], "created_utc": utc_now(), "execution_root": BUNDLE,
         "master_trace_schema": SCHEMA_VERSION, "sft_schema": SFT_SCHEMA_VERSION, "sft_compiler": COMPILER_VERSION,
         "sft_compiler_70b": SFT_COMPILER_VERSION, "prompt_template_sha256": prompts["template_sha256"],
         "teacher": {"name": cfg["teacher_name"], "model": cfg["teacher_model"], "revision": cfg["teacher_revision"],
                     "seed": cfg["teacher_seed"], "snapshot_dir": hf_snapshot_dir(cfg["teacher_model"], cfg["teacher_revision"]),
                     "engine": cfg["engine"], "decoding": cfg["decoding"], "user_model": cfg["user_model"],
                     "diagnostics": cfg.get("diagnostics")},
         "teacher_config": _entry(cfg["_config_path"]),
         "active_bank": bank, "episode_bank_hash": bank["bank_manifest_hash"],
         "official_test_manifest": _entry(resolve(cfg["official_manifest"])),
         "prompts": [_entry(prompts["instruction_path"]), _entry(prompts["last_turn_path"])],
         "bank_files": [_entry(os.path.join(bank_dir, f), True) for f in ("train.jsonl", "val.jsonl", "synthetic_test.jsonl")]
                       + [_entry(os.path.join(bank_dir, f)) for f in ("bank_manifest.json", "title_vocabulary.json")],
         "master_traces": {s: _entry(trace_file(cfg, s), True) for s in cfg["splits"] if os.path.exists(trace_file(cfg, s))},
         "sft": {s: _entry(sft_file(cfg, s), True) for s in cfg["sft_splits"]},
         "pre_job_d_frozen": [], "reports": [], "reused_frozen_code": [], "teacher_code": [], "code_state": git_state()}
    m["sft"]["stats"] = _entry(os.path.join(tdir, "stats.json"))
    m["sft"]["compile_summary"] = _entry(os.path.join(resolve(cfg["sft_dir"]), "compile_summary.json"))
    for key in ("frozen_manifest_v1", "frozen_sha256_list"):
        p = resolve(cfg[key])
        if os.path.exists(p):
            m["pre_job_d_frozen"].append(_entry(p))
    m["pre_job_d_manifest_sha256"] = next((e["sha256"] for e in m["pre_job_d_frozen"] if e["path"].endswith("_manifest.json")), None)
    sdir = resolve(cfg["sft_dir"])
    for p in [os.path.join(sdir, "sft_qc.json"), os.path.join(sdir, "sft_stats.json"), os.path.join(sdir, "report.md"),
              os.path.join(tdir, "report.md"), os.path.join(rdir, "master_trace_70b_qc.json"),
              os.path.join(rdir, "master_trace_70b_report.json"), os.path.join(rdir, "master_trace_70b_report.md"),
              os.path.join(smoke_dir(cfg), "smoke_report.json"), os.path.join(smoke_dir(cfg), "smoke_qc.json")]:
        if os.path.exists(p):
            m["reports"].append(_entry(p))
    for f in REUSED_FROZEN_CODE:
        m["reused_frozen_code"].append(_entry(os.path.join(BUNDLE, f)))
    for f in TEACHER_CODE:
        m["teacher_code"].append(_entry(os.path.join(BUNDLE, f)))
    m["job_s70_ready_paths"] = {s: os.path.abspath(sft_file(cfg, s)) for s in cfg["sft_splits"]}
    return m


def all_entries(m: dict):
    yield m["teacher_config"]
    yield m["official_test_manifest"]
    yield from m["prompts"]
    yield from m["bank_files"]
    yield from m["master_traces"].values()
    yield from m["sft"].values()
    yield from m["pre_job_d_frozen"]
    yield from m["reports"]
    yield from m["reused_frozen_code"]
    yield from m["teacher_code"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    out_json, out_txt = frozen_manifest_path(cfg), frozen_sha256_path(cfg)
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
