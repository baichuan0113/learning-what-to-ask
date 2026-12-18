"""Action-only SFT datasets for the two remaining teachers (job 3 ablation): the SAME recipe as the frozen
sft/word_sft_v1/elbo_eig_action_only dataset, applied to the ELBO+Random and Exact Bayes+EIG master traces.

    python stage2_word_guess/compile_sft_action_only.py --compile [--traces-dir ...] [--out-dir ...]
    python stage2_word_guess/compile_sft_action_only.py --validate [--require-tokenizer]
    python stage2_word_guess/compile_sft_action_only.py --compile --validate --limit 3 --out-dir /tmp/scratch   # login-node smoke

Datasets (train + val only; synthetic_test is never compiled):
    sft/word_sft_v1/elbo_random_action_only/, exact_eig_action_only/        variant "action_only" (<attempt> only)
Every record is built by the hash-frozen v1 compiler (compile_sft.compile_record) from the frozen v1 master traces; the
manifest schema equals compile_sft.compile_all's.  Validation = compile_sft.validate_dataset (byte re-derivation from the
trace, feedback / consistent-set checks, no official word, token lengths <= MAX_SEQ_LENGTH).  The combined QC is written to
<out-dir>/action_only_extra_qc.json + action_only_extra_report.md -- the frozen qc.json / report.md of word_pre_job_d_v1
are never touched.  --limit N compiles and validates only the first N traces per split (truncated trace copies are written
under <out-dir>/_traces_limit/) and is refused for the real SFT_DIR.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Optional

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from common import (DEFAULT_BASE_MODEL, SFT_DIR, TRACES_DIR, base_model_ref, read_jsonl, relpath, sha256_file,  # noqa: E402
                    write_json_atomic, write_jsonl, write_text_atomic)
from compile_sft import (MAX_SEQ_LENGTH, SFT_SPLITS, _tokenizer, compile_record, report_text,  # noqa: E402  (frozen v1 compiler, import only)
                         validate_dataset)
from master_traces import trace_path  # noqa: E402
from sft_format import COMPILER_VERSION, SFT_SCHEMA_VERSION, template_info  # noqa: E402

DATASETS_AO = [("elbo_random", "action_only", "elbo_random_action_only"),
               ("exact_eig", "action_only", "exact_eig_action_only")]          # (teacher, variant, dataset name)
QC_NAME = "action_only_extra_qc.json"
REPORT_NAME = "action_only_extra_report.md"
REPORT_TITLE = "# SFT dataset QC report (word_sft_v1 action-only extra: elbo_random / exact_eig, job 3)"


def compile_all_ao(traces_dir: str = TRACES_DIR, out_dir: str = SFT_DIR, log=print) -> None:
    tpl = template_info()
    for teacher, variant, name in DATASETS_AO:
        ddir = os.path.join(out_dir, name)
        man = {"schema_version": SFT_SCHEMA_VERSION, "compiler_version": COMPILER_VERSION, "dataset": name, "teacher": teacher,
               "variant": variant, "prompt_template_sha256": tpl["template_sha256"], "instruction_file_sha256": tpl["instruction_file_sha256"],
               "splits": {}}
        for split in SFT_SPLITS:
            recs = [compile_record(tr, variant, tpl["template_sha256"]) for tr in read_jsonl(trace_path(teacher, split, traces_dir))]
            path = os.path.join(ddir, f"{split}.jsonl")
            write_jsonl(path, recs)
            man["splits"][split] = {"path": f"{split}.jsonl", "n": len(recs), "sha256": sha256_file(path),
                                    "source_trace": os.path.relpath(trace_path(teacher, split, traces_dir), traces_dir)}
            log(f"[sft_ao] {name}/{split}: {len(recs)} dialogues")
        write_json_atomic(os.path.join(ddir, "manifest.json"), man)


def validate_all_ao(traces_dir: str = TRACES_DIR, out_dir: str = SFT_DIR, tok=None) -> dict:
    res = {"datasets": {}, "status": "PASS", "max_seq_length": MAX_SEQ_LENGTH, "tokenizer": None if tok is None else base_model_ref(DEFAULT_BASE_MODEL),
           "compiler": "compile_sft_action_only (records by the frozen compile_sft.compile_record)", "compiler_version": COMPILER_VERSION,
           "schema_version": SFT_SCHEMA_VERSION, "traces_dir": relpath(traces_dir), "out_dir": relpath(out_dir)}
    for teacher, variant, name in DATASETS_AO:
        try:
            v = validate_dataset(name, teacher, variant, traces_dir, out_dir, tok)
        except Exception as e:  # noqa: BLE001  (validate_dataset asserts; report instead of crashing)
            v = {"dataset": name, "teacher": teacher, "variant": variant, "stats": {}, "hard_fail": [f"{name}: {e!r}"], "status": "FAIL"}
        res["datasets"][name] = v
        if v["status"] != "PASS":
            res["status"] = "FAIL"
    return res


def report_text_ao(v: dict) -> str:
    body = report_text(v).split("\n", 1)[1]
    return REPORT_TITLE + "\n" + body


def limited_traces_dir(traces_dir: str, out_dir: str, limit: int, log=print) -> str:
    """Truncated copies of the train/val traces (first `limit` rows) for a login-node smoke of the compiler."""
    tdir = os.path.join(out_dir, "_traces_limit")
    for teacher, _v, _n in DATASETS_AO:
        for split in SFT_SPLITS:
            rows = read_jsonl(trace_path(teacher, split, traces_dir))[:limit]
            write_jsonl(trace_path(teacher, split, tdir), rows)
    log(f"[sft_ao] --limit {limit}: truncated trace copies under {tdir}")
    return tdir


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--traces-dir", default=TRACES_DIR, dest="traces_dir")
    ap.add_argument("--out-dir", default=SFT_DIR, dest="out_dir")
    ap.add_argument("--limit", type=int, default=None, help="smoke only: first N traces per split (refused for the real SFT_DIR)")
    ap.add_argument("--require-tokenizer", action="store_true", dest="require_tokenizer", help="--validate fails if the tokenizer is unavailable")
    args = ap.parse_args(argv)
    traces_dir: str = args.traces_dir
    if args.limit is not None:
        if os.path.abspath(args.out_dir) == os.path.abspath(SFT_DIR):
            print(f"STOP: --limit is a smoke of the compiler; it must not write into the real SFT dir {relpath(SFT_DIR)}")
            return 2
        traces_dir = limited_traces_dir(args.traces_dir, args.out_dir, args.limit)
    if args.compile:
        compile_all_ao(traces_dir, args.out_dir)
    if args.validate:
        tok = _tokenizer()
        if tok is None and args.require_tokenizer:
            print("STOP: tokenizer unavailable and --require-tokenizer given")
            return 1
        v = validate_all_ao(traces_dir, args.out_dir, tok)
        write_json_atomic(os.path.join(args.out_dir, QC_NAME), v)
        write_text_atomic(os.path.join(args.out_dir, REPORT_NAME), report_text_ao(v))
        print(report_text_ao(v))
        return 0 if v["status"] == "PASS" else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
