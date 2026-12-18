"""SFT statistics report (plan section 15.4): dialogue / message / character counts, token statistics for
locally cached tokenizers (``--tokenizer`` repeatable, local_files_only), question diversity, repeated-pair
rate, first-question distribution, recommendation agreement with the true optimum (from the traces).
Writes <sft-dir>/report.md and <sft-dir>/sft_stats.json.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from collections import Counter
from typing import Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from master_trace_schema import (BUDGET, SFT_SPLITS, TEACHER_DISPLAY, TEACHERS, read_jsonl, sha256_file,  # noqa: E402
                                 trace_path, write_json)
from sft_format import parse_question  # noqa: E402

MAX_SEQ_LENGTH = 4096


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
    except Exception as e:
        print(f"  tokenizer {name}: unavailable locally ({type(e).__name__}: {str(e)[:80]})")
        return None


def file_stats(rows: List[dict], traces: Optional[List[dict]], tokenizers: Dict[str, object]) -> dict:
    chars_total, chars_assistant, n_msgs = [], [], []
    tok_total = {k: [] for k in tokenizers}
    tok_assist = {k: [] for k in tokenizers}
    tok_fmt = {}
    first_q, distinct_pairs, repeat_rate, agree = Counter(), [], [], []
    for r_i, r in enumerate(rows):
        msgs = r["messages"]
        n_msgs.append(len(msgs))
        chars_total.append(sum(len(m["content"]) for m in msgs))
        chars_assistant.append(sum(len(m["content"]) for m in msgs if m["role"] == "assistant"))
        qs = [tuple(sorted(parse_question(msgs[2 + 2 * k]["content"]))) for k in range(BUDGET)]
        first_q[qs[0]] += 1
        distinct_pairs.append(len(set(qs)))
        repeat_rate.append(1.0 - len(set(qs)) / BUDGET)
        if traces is not None:
            agree.append(float(traces[r_i]["success_at_10"]))
        for k, tok in tokenizers.items():
            try:
                text = tok.apply_chat_template(msgs, tokenize=False)
                tok_fmt[k] = "chat_template"
            except Exception:
                text = "\n".join(f"{m['role']}: {m['content']}" for m in msgs)
                tok_fmt[k] = "plain_concat"
            tok_total[k].append(len(tok(text, add_special_tokens=False)["input_ids"]))
            tok_assist[k].append(sum(len(tok(m["content"], add_special_tokens=False)["input_ids"]) for m in msgs if m["role"] == "assistant"))
    out = {"dialogues": len(rows), "assistant_question_targets": len(rows) * BUDGET, "final_answer_targets": len(rows),
           "messages_per_dialogue": _pct(n_msgs), "chars_per_dialogue": _pct(chars_total),
           "supervised_assistant_chars_per_dialogue": _pct(chars_assistant),
           "distinct_pairs_per_dialogue": _pct(distinct_pairs), "repeated_pair_rate": float(np.mean(repeat_rate)),
           "first_question_top5": [[f"{a}-{b}", n] for (a, b), n in first_q.most_common(5)],
           "n_distinct_first_questions": len(first_q),
           "recommendation_is_true_optimum_rate": float(np.mean(agree)) if agree else None, "tokens": {}}
    for k in tokenizers:
        tt = tok_total[k]
        out["tokens"][k] = {"format": tok_fmt.get(k), "tokens_per_dialogue": _pct(tt),
                            "supervised_assistant_tokens_per_dialogue": _pct(tok_assist[k]),
                            "n_over_max_seq_length": int(sum(1 for v in tt if v > MAX_SEQ_LENGTH)), "max_seq_length": MAX_SEQ_LENGTH}
    return out


def to_markdown(rep: dict) -> str:
    L = [f"# SFT dataset report ({rep['schema_version']})\n", f"Generated: {rep['generated_utc']}\n",
         f"- SFT dir: `{rep['sft_dir']}`", f"- Prompt template sha256: `{rep['prompt_template_sha256']}`",
         f"- Question budget: {BUDGET}; final target = the teacher's own recommendation (D12)",
         f"- Tokenizers used: {', '.join(rep['tokenizers_used']) or 'none'}\n"]
    for teacher, per_split in rep["teachers"].items():
        L.append(f"## {TEACHER_DISPLAY.get(teacher, teacher)} (`{teacher}`)\n")
        L.append("| split | rows | question targets | final targets | sha256 | chars/dialogue mean / p95 / max | distinct pairs | repeated-pair rate | rec = true optimum |")
        L.append("|---|---:|---:|---:|---|---|---:|---:|---:|")
        for split, s in per_split.items():
            c = s["chars_per_dialogue"]
            L.append(f"| {split} | {s['dialogues']} | {s['assistant_question_targets']} | {s['final_answer_targets']} | `{s['sha256'][:16]}…` | "
                     f"{c['mean']:.0f} / {c['p95']:.0f} / {c['max']:.0f} | {s['distinct_pairs_per_dialogue']['mean']:.2f} | {s['repeated_pair_rate']:.3f} | "
                     f"{s['recommendation_is_true_optimum_rate'] if s['recommendation_is_true_optimum_rate'] is None else round(s['recommendation_is_true_optimum_rate'], 3)} |")
        for split, s in per_split.items():
            L.append(f"- {split}: first question top-5 {s['first_question_top5']} ({s['n_distinct_first_questions']} distinct)")
            for k, t in s["tokens"].items():
                a, b = t["tokens_per_dialogue"], t["supervised_assistant_tokens_per_dialogue"]
                L.append(f"- {split} / tokenizer `{k}` ({t['format']}): tokens/dialogue mean {a['mean']:.0f}, p50 {a['p50']:.0f}, p95 {a['p95']:.0f}, "
                         f"max {a['max']:.0f}; over {t['max_seq_length']}: {t['n_over_max_seq_length']}; supervised assistant tokens mean {b['mean']:.1f}/dialogue")
        L.append("")
    L.append("Only assistant messages (10 questions + 1 recommendation per dialogue) are supervised targets; system/user messages are context.\n")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-dir", required=True, dest="sft_dir")
    ap.add_argument("--traces-dir", default=None, dest="traces_dir")
    ap.add_argument("--teachers", default=",".join(TEACHERS))
    ap.add_argument("--splits", default=",".join(SFT_SPLITS))
    ap.add_argument("--tokenizer", action="append", default=[])
    args = ap.parse_args(argv)
    toks = {n: t for n in args.tokenizer if (t := _load_tokenizer(n)) is not None}
    with open(os.path.join(args.sft_dir, "compile_summary.json")) as f:
        cs = json.load(f)
    rep = {"schema_version": cs["schema_version"], "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "sft_dir": os.path.abspath(args.sft_dir), "prompt_template_sha256": cs["prompts"]["template_sha256"],
           "tokenizers_used": list(toks), "tokenizers_requested": args.tokenizer, "teachers": {}}
    for teacher in args.teachers.split(","):
        rep["teachers"][teacher] = {}
        for split in args.splits.split(","):
            p = os.path.join(args.sft_dir, teacher, f"{split}.jsonl")
            rows = read_jsonl(p)
            traces = read_jsonl(trace_path(args.traces_dir, split, teacher)) if args.traces_dir else None
            s = file_stats(rows, traces, toks)
            s["path"], s["sha256"] = os.path.abspath(p), sha256_file(p)
            rep["teachers"][teacher][split] = s
            print(f"  {teacher:20s} {split:5s} rows={s['dialogues']:5d} chars/dialogue mean={s['chars_per_dialogue']['mean']:.0f} repeat={s['repeated_pair_rate']:.3f}"
                  + "".join(f" tokens[{k}] max={t['tokens_per_dialogue']['max']:.0f} over4096={t['n_over_max_seq_length']}" for k, t in s["tokens"].items()))
    write_json(os.path.join(args.sft_dir, "sft_stats.json"), rep)
    with open(os.path.join(args.sft_dir, "report.md"), "w") as f:
        f.write(to_markdown(rep))
    print(f"wrote {args.sft_dir}/report.md and sft_stats.json")
    over = sum(t["n_over_max_seq_length"] for per in rep["teachers"].values() for s in per.values() for t in s["tokens"].values())
    if over:
        print(f"  ERROR: {over} dialogues exceed max_seq_length {MAX_SEQ_LENGTH}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
