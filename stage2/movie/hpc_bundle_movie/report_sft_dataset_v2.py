"""Token / character statistics of a v2 (belief-scratchpad) SFT dataset with the student tokenizer (v2 plan D6):
tokens per dialogue (mean / p95 / max, count over --max-seq-length), supervised assistant tokens, scratchpad
tokens (belief per turn, scores line), scores-consistency rate.  Writes <sft-dir>/report.md + sft_stats.json.

    MTP_OFFLINE=1 python report_sft_dataset_v2.py --sft-dir data/movie_recommendation/sft/movie_sft_v2 \
        --tokenizer meta-llama/Llama-3.1-8B-Instruct --max-seq-length 6144
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from typing import List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from master_trace_schema import SFT_SPLITS, TEACHER_DISPLAY, TEACHERS, read_jsonl, sha256_file, write_json  # noqa: E402
from sft_format_v2 import split_scratchpad  # noqa: E402


def _pct(x: List[float]) -> dict:
    a = np.asarray(x, dtype=float)
    return {} if len(a) == 0 else {"mean": float(a.mean()), "p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)),
                                   "p99": float(np.percentile(a, 99)), "max": float(a.max()), "min": float(a.min())}


def file_stats(rows: List[dict], tok, max_seq_length: int) -> dict:
    n_tok, n_sup, n_belief, n_scores = [], [], [], []
    cons = 0
    for r in rows:
        m = r["messages"]
        cons += bool(r.get("scores_consistent"))
        if tok is not None:
            text = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
            n_tok.append(len(tok(text, add_special_tokens=False)["input_ids"]))
            n_sup.append(sum(len(tok(x["content"], add_special_tokens=False)["input_ids"]) + 1 for x in m if x["role"] == "assistant"))
            sp = split_scratchpad(m[2]["content"])
            if sp["belief"]:
                n_belief.append(len(tok(sp["belief"], add_special_tokens=False)["input_ids"]))
            spf = split_scratchpad(m[-1]["content"])
            if spf["scores"]:
                n_scores.append(len(tok(spf["scores"], add_special_tokens=False)["input_ids"]))
    out = {"rows": len(rows), "variant": rows[0].get("variant") if rows else None,
           "chars_per_dialogue": _pct([sum(len(x["content"]) for x in r["messages"]) for r in rows]),
           "scores_consistent_rate": cons / max(len(rows), 1)}
    if tok is not None:
        out.update({"tokens_per_dialogue": _pct(n_tok), "over_max_seq_length": int(sum(t > max_seq_length for t in n_tok)),
                    "max_seq_length": max_seq_length, "supervised_tokens_per_dialogue": _pct(n_sup),
                    "belief_tokens_per_turn": _pct(n_belief), "scores_line_tokens": _pct(n_scores)})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-dir", required=True, dest="sft_dir")
    ap.add_argument("--teachers", default=",".join(TEACHERS))
    ap.add_argument("--splits", default=",".join(SFT_SPLITS))
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--max-seq-length", type=int, default=6144, dest="max_seq_length")
    args = ap.parse_args(argv)
    tok = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    rep = {"generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "sft_dir": os.path.abspath(args.sft_dir), "tokenizer": args.tokenizer, "max_seq_length": args.max_seq_length, "files": {}}
    L = [f"# v2 SFT dataset report — {os.path.basename(os.path.normpath(args.sft_dir))}", "",
         f"Generated {rep['generated_utc']}; tokenizer {args.tokenizer}; max_seq_length {args.max_seq_length}.", "",
         "| split/teacher | rows | variant | tokens mean / p95 / max | over max | supervised tokens mean | belief tokens/turn | scores line tokens | scores-consistent | sha256 |",
         "|---|---:|---|---|---:|---:|---:|---:|---:|---|"]
    worst = 0
    for teacher in args.teachers.split(","):
        for split in args.splits.split(","):
            p = os.path.join(args.sft_dir, teacher, f"{split}.jsonl")
            if not os.path.exists(p):
                continue
            rows = read_jsonl(p)
            st = file_stats(rows, tok, args.max_seq_length)
            st["sha256"] = sha256_file(p)
            rep["files"][f"{split}/{teacher}"] = st
            t = st.get("tokens_per_dialogue", {})
            worst = max(worst, int(t.get("max", 0)))
            L.append(f"| {split}/{TEACHER_DISPLAY.get(teacher, teacher)} | {st['rows']} | {st['variant']} | "
                     f"{t.get('mean', float('nan')):.0f} / {t.get('p95', float('nan')):.0f} / {t.get('max', float('nan')):.0f} | "
                     f"{st.get('over_max_seq_length', 'n/a')} | {st.get('supervised_tokens_per_dialogue', {}).get('mean', float('nan')):.0f} | "
                     f"{st.get('belief_tokens_per_turn', {}).get('mean', float('nan')):.1f} | {st.get('scores_line_tokens', {}).get('mean', float('nan')):.0f} | "
                     f"{st['scores_consistent_rate']:.3f} | `{st['sha256'][:12]}…` |")
    rep["longest_dialogue_tokens"] = worst
    L += ["", f"Longest dialogue: {worst} tokens (limit {args.max_seq_length})."]
    write_json(os.path.join(args.sft_dir, "sft_stats.json"), rep)
    with open(os.path.join(args.sft_dir, "report.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
