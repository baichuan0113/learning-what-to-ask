"""Freeze/version/hash the pre-Job-D artifacts (plan section 15.5): writes
data/movie_recommendation/frozen/movie_pre_job_d_<version>_{manifest.json,sha256.txt}.
Refuses to overwrite an existing version unless --force."""

from __future__ import annotations

import argparse
import datetime
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from master_trace_schema import (SCHEMA_VERSION, SFT_SPLITS, TEACHERS, bank_info, read_jsonl, sha256_file,  # noqa: E402
                                 write_json)
from sft_format import SFT_SCHEMA_VERSION, load_prompts  # noqa: E402

TEACHER_SOURCE_FILES = ["mtp_validation.py", "constrained_elbo.py", "run_experiment.py", "latent_pref/__init__.py",
                        "latent_pref/active.py", "latent_pref/variational.py", "latent_pref/likelihoods.py",
                        "latent_pref/inference.py", "teacher_adapter.py", "movie_environment.py", "movie_task.py",
                        "particle_eig_diagnostics.py"]
PIPELINE_FILES = ["movie_generator.py", "validate_episode.py", "report_episode_bank.py", "generate_episode_bank.py",
                  "master_trace_schema.py", "generate_master_traces.py", "validate_master_traces.py",
                  "report_master_traces.py", "stage1_regression.py", "sft_format.py", "compile_sft_dataset.py",
                  "validate_sft_dataset.py", "report_sft_dataset.py", "freeze_pre_job_d.py", "pre_job_d_report.py",
                  "run_pre_job_d_pipeline.sh"]


def _entry(path: str, root: str, count_rows: bool = False) -> dict:
    e = {"path": os.path.relpath(path, root), "sha256": sha256_file(path), "bytes": os.path.getsize(path)}
    if count_rows:
        e["rows"] = len(read_jsonl(path))
    return e


def build_manifest(root, bank_dir, official, traces_dir, sft_dir, version, extra_reports):
    prompts = load_prompts()
    m = {"version": version, "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
         "execution_root": os.path.abspath(root), "master_trace_schema": SCHEMA_VERSION, "sft_schema": SFT_SCHEMA_VERSION,
         "active_bank": bank_info(bank_dir), "official_test_manifest": _entry(official, root),
         "prompt_template_sha256": prompts["template_sha256"],
         "prompts": [_entry(prompts["instruction_path"], root), _entry(prompts["last_turn_path"], root)],
         "teacher_source_files": [_entry(os.path.join(root, f), root) for f in TEACHER_SOURCE_FILES],
         "pipeline_files": [_entry(os.path.join(root, f), root) for f in PIPELINE_FILES if os.path.exists(os.path.join(root, f))],
         "bank_files": [_entry(os.path.join(bank_dir, f), root, True) for f in ("train.jsonl", "val.jsonl", "synthetic_test.jsonl")]
                       + [_entry(os.path.join(bank_dir, f), root) for f in ("bank_manifest.json", "title_vocabulary.json")],
         "master_traces": {}, "sft": {}, "reports": []}
    for split in SFT_SPLITS:
        for t in TEACHERS:
            m["master_traces"][f"{split}/{t}"] = _entry(os.path.join(traces_dir, split, f"{t}.jsonl"), root, True)
            m["sft"][f"{split}/{t}"] = _entry(os.path.join(sft_dir, t, f"{split}.jsonl"), root, True)
    for t in TEACHERS:
        m["master_traces"][f"synthetic_test/{t}"] = _entry(os.path.join(traces_dir, "synthetic_test", f"{t}.jsonl"), root, True)
        m["sft"][f"stats/{t}"] = _entry(os.path.join(sft_dir, t, "stats.json"), root)
    for p in extra_reports:
        if os.path.exists(p):
            m["reports"].append(_entry(p, root))
    m["job_d_ready_paths"] = {t: {s: os.path.abspath(os.path.join(sft_dir, t, f"{s}.jsonl")) for s in SFT_SPLITS} for t in TEACHERS}
    return m


def all_entries(m: dict):
    yield m["official_test_manifest"]
    for k in ("prompts", "teacher_source_files", "pipeline_files", "bank_files", "reports"):
        yield from m[k]
    yield from m["master_traces"].values()
    yield from m["sft"].values()


def main(argv=None):
    ap = argparse.ArgumentParser()
    d = os.path.join(HERE, "data", "movie_recommendation")
    ap.add_argument("--root", default=HERE)
    ap.add_argument("--bank", default=os.path.join(d, "episode_bank_main"))
    ap.add_argument("--official", default=os.path.join(d, "official_test_manifest.json"))
    ap.add_argument("--traces-dir", default=os.path.join(d, "master_traces"), dest="traces_dir")
    ap.add_argument("--sft-dir", default=os.path.join(d, "sft", "movie_sft_v1"), dest="sft_dir")
    ap.add_argument("--frozen-dir", default=os.path.join(d, "frozen"), dest="frozen_dir")
    ap.add_argument("--teacher-reference-dir", default=os.path.join(d, "teacher_reference"), dest="ref_dir")
    ap.add_argument("--version", default="v1")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    out_json = os.path.join(args.frozen_dir, f"movie_pre_job_d_{args.version}_manifest.json")
    out_txt = os.path.join(args.frozen_dir, f"movie_pre_job_d_{args.version}_sha256.txt")
    if (os.path.exists(out_json) or os.path.exists(out_txt)) and not args.force:
        print(f"refusing to overwrite frozen {args.version} ({out_json}); use --version v2 (or --force)")
        return 3
    reports = [os.path.join(args.traces_dir, "reports", f) for f in ("master_trace_qc.json", "master_trace_report.json", "master_trace_report.md")]
    reports += [os.path.join(args.sft_dir, f) for f in ("sft_qc.json", "sft_stats.json", "report.md", "compile_summary.json")]
    reports += [os.path.join(args.ref_dir, f) for f in ("stage1_regression.json", "report.md")]
    reports += [os.path.join(args.bank, f) for f in ("dataset_report.json", "dataset_report.md", "validation.json")]
    m = build_manifest(args.root, args.bank, args.official, args.traces_dir, args.sft_dir, args.version, reports)
    write_json(out_json, m)
    with open(out_txt, "w") as f:
        for e in all_entries(m):
            f.write(f"{e['sha256']}  {e['path']}\n")
    n = sum(1 for _ in all_entries(m))
    print(f"frozen {args.version}: {n} files hashed -> {out_json}, {out_txt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
