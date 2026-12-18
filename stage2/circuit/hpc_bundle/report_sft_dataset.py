"""SFT statistics report (plan section 34): dialogue / message / character
counts always; token statistics only for tokenizers already present locally
(``--tokenizer`` may be given several times; loaded with local_files_only, no
download).  Writes <sft-dir>/report.md and <sft-dir>/sft_stats.json.
"""

from __future__ import annotations

import argparse
import datetime
import os
import sys
from typing import Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from master_trace_schema import (BENCHMARK_QUERY_BUDGET, SFT_SPLITS, TEACHER_DISPLAY,  # noqa: E402
                                 TEACHERS, read_jsonl, sha256_file, write_json)


def _pct(x: List[float]) -> dict:
    a = np.asarray(x, dtype=float)
    if len(a) == 0:
        return {}
    return {"mean": float(a.mean()), "p50": float(np.percentile(a, 50)), "p90": float(np.percentile(a, 90)),
            "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)), "max": float(a.max()),
            "min": float(a.min()), "total": float(a.sum())}


def _load_tokenizer(name: str):
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(name, local_files_only=True)
    except Exception as e:                                     # not installed / not cached
        print(f"  tokenizer {name}: unavailable locally ({type(e).__name__}: {str(e)[:80]})")
        return None


def _apply_chat_template(tok, msgs: List[dict]) -> Optional[str]:
    try:
        return tok.apply_chat_template(msgs, tokenize=False)
    except Exception:
        return None


def file_stats(rows: List[dict], tokenizers: Dict[str, object]) -> dict:
    chars_total, chars_assistant, n_msgs = [], [], []
    tok_total: Dict[str, List[int]] = {k: [] for k in tokenizers}
    tok_assist: Dict[str, List[int]] = {k: [] for k in tokenizers}
    tok_fmt: Dict[str, str] = {}
    for r in rows:
        msgs = r["messages"]
        n_msgs.append(len(msgs))
        chars_total.append(sum(len(m["content"]) for m in msgs))
        chars_assistant.append(sum(len(m["content"]) for m in msgs if m["role"] == "assistant"))
        for k, tok in tokenizers.items():
            text = _apply_chat_template(tok, msgs)
            tok_fmt[k] = "chat_template" if text is not None else "plain_concat"
            if text is None:
                text = "\n".join(f"{m['role']}: {m['content']}" for m in msgs)
            tok_total[k].append(len(tok(text, add_special_tokens=False)["input_ids"]))
            tok_assist[k].append(sum(len(tok(m["content"], add_special_tokens=False)["input_ids"])
                                     for m in msgs if m["role"] == "assistant"))
    out = {"dialogues": len(rows), "assistant_query_targets": len(rows) * BENCHMARK_QUERY_BUDGET,
           "final_answer_targets": len(rows), "assistant_messages_per_dialogue": BENCHMARK_QUERY_BUDGET + 1,
           "messages_per_dialogue": _pct(n_msgs), "chars_per_dialogue": _pct(chars_total),
           "supervised_assistant_chars_per_dialogue": _pct(chars_assistant),
           "turn_counts": {"queries": BENCHMARK_QUERY_BUDGET, "environment_answers": BENCHMARK_QUERY_BUDGET, "final_guess": 1},
           "tokens": {}}
    for k in tokenizers:
        out["tokens"][k] = {"format": tok_fmt.get(k), "tokens_per_dialogue": _pct(tok_total[k]),
                            "supervised_assistant_tokens_per_dialogue": _pct(tok_assist[k])}
    return out


def to_markdown(rep: dict) -> str:
    L = [f"# SFT dataset report ({rep['schema_version']})\n", f"Generated: {rep['generated_utc']}\n",
         f"- SFT dir: `{rep['sft_dir']}`", f"- Prompt template sha256: `{rep['prompt_template_sha256']}`",
         f"- Query budget: {BENCHMARK_QUERY_BUDGET} (only interactions[:18] compiled; final target = teacher MAP@18)",
         f"- Tokenizers used: {', '.join(rep['tokenizers_used']) or 'none'}; "
         f"intended student tokenizer: **{rep['student_tokenizer_status']}**\n"]
    for teacher, per_split in rep["teachers"].items():
        L.append(f"## {TEACHER_DISPLAY.get(teacher, teacher)} (`{teacher}`)\n")
        L.append("| split | rows | query targets | final targets | sha256 | chars/dialogue mean / p50 / p90 / p95 / p99 / max | messages/dialogue |")
        L.append("|---|---:|---:|---:|---|---|---:|")
        for split, s in per_split.items():
            c = s["chars_per_dialogue"]
            L.append(f"| {split} | {s['dialogues']} | {s['assistant_query_targets']} | {s['final_answer_targets']} | "
                     f"`{s['sha256'][:16]}…` | {c['mean']:.0f} / {c['p50']:.0f} / {c['p90']:.0f} / {c['p95']:.0f} / "
                     f"{c['p99']:.0f} / {c['max']:.0f} | {s['messages_per_dialogue']['mean']:.0f} |")
        for split, s in per_split.items():
            for k, t in s["tokens"].items():
                a, b = t["tokens_per_dialogue"], t["supervised_assistant_tokens_per_dialogue"]
                L.append(f"- {split} / tokenizer `{k}` ({t['format']}): tokens/dialogue mean {a['mean']:.0f}, "
                         f"p50 {a['p50']:.0f}, p90 {a['p90']:.0f}, p95 {a['p95']:.0f}, p99 {a['p99']:.0f}, "
                         f"max {a['max']:.0f}; supervised assistant tokens total {b['total']:.0f} "
                         f"(mean {b['mean']:.1f}/dialogue)")
        L.append("")
    L.append("Only assistant messages (18 queries + 1 final guess per dialogue) are supervised targets; "
             "system/user messages are context (plan section 28). Roles are preserved for assistant-only loss masking in Job D.\n")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-dir", required=True, dest="sft_dir")
    ap.add_argument("--teachers", default=",".join(TEACHERS))
    ap.add_argument("--splits", default=",".join(SFT_SPLITS))
    ap.add_argument("--tokenizer", action="append", default=[], help="local HF tokenizer name/path (repeatable)")
    args = ap.parse_args(argv)
    toks = {n: t for n in args.tokenizer if (t := _load_tokenizer(n)) is not None}
    import json
    with open(os.path.join(args.sft_dir, "compile_summary.json")) as f:
        cs = json.load(f)
    rep = {"schema_version": cs["schema_version"], "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "sft_dir": os.path.abspath(args.sft_dir), "prompt_template_sha256": cs["prompts"]["template_sha256"],
           "tokenizers_used": list(toks), "tokenizers_requested": args.tokenizer,
           "student_tokenizer_status": "PENDING (student model not chosen; token statistics above are for locally cached candidate tokenizers only)"
           if toks else "PENDING for Job-D setup (no local tokenizer used)",
           "teachers": {}}
    for teacher in args.teachers.split(","):
        rep["teachers"][teacher] = {}
        for split in args.splits.split(","):
            p = os.path.join(args.sft_dir, teacher, f"{split}.jsonl")
            rows = read_jsonl(p)
            s = file_stats(rows, toks)
            s["path"], s["sha256"] = os.path.abspath(p), sha256_file(p)
            rep["teachers"][teacher][split] = s
            print(f"  {teacher:16s} {split:5s} rows={s['dialogues']:5d} chars/dialogue mean={s['chars_per_dialogue']['mean']:.0f}")
    write_json(os.path.join(args.sft_dir, "sft_stats.json"), rep)
    with open(os.path.join(args.sft_dir, "report.md"), "w") as f:
        f.write(to_markdown(rep))
    print(f"wrote {args.sft_dir}/report.md and sft_stats.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
