"""Stage 3b dataset QC (plan phase 3 / section 21.5-21.6): per file counts, EIG statistics, low-contrast counts, hard-target position
balance (chi-square vs uniform on the contrast sets), duplicate candidates / legality, no label in the prompt, token lengths.

    python build/qc_dataset.py --out docs/dataset_qc.md"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STAGE3B = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from s3b_common import K, LETTERS, assert_no_label_in_prompt, read_jsonl  # noqa: E402


def qc_file(path, tok=None):
    rows = read_jsonl(path)
    n = len(rows)
    low = sum(r["low_contrast"] for r in rows)
    contrast = [r for r in rows if not r["low_contrast"]]
    pos = np.array([LETTERS.index(r["hard_target"]) for r in contrast])
    counts = np.bincount(pos, minlength=K) if len(pos) else np.zeros(K)
    exp = len(pos) / K if len(pos) else 0
    chi2 = float(((counts - exp) ** 2 / exp).sum()) if exp else float("nan")
    dup = sum(len({c["payload"] for c in r["candidates"]}) != K for r in rows)
    illegal = sum(not all(c["legal"] for c in r["candidates"]) for r in rows)
    for r in rows:
        assert_no_label_in_prompt(r)
    eig = np.array([r["eig_raw"] for r in rows]) if rows else np.zeros((0, K))
    spread = np.array([r["eig_spread"] for r in rows]) if rows else np.zeros(0)
    n_opt = np.array([len(r["optimal_ids"]) for r in contrast]) if contrast else np.zeros(0)
    toks = None
    if tok is not None and rows:
        idx = np.linspace(0, n - 1, min(n, 400)).astype(int)
        lens = [len(tok(tok.apply_chat_template([{"role": "user", "content": rows[i]["prompt"]}], tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"]) for i in idx]
        toks = {"sampled": len(idx), "mean": float(np.mean(lens)), "p95": float(np.percentile(lens, 95)), "max": int(max(lens))}
    return {"file": path, "n": n, "n_low_contrast": low, "n_contrast": len(contrast), "hard_position_counts": counts.tolist(), "chi2_vs_uniform_7df": chi2,
            "duplicates": dup, "illegal": illegal, "eig_min": float(eig.min()) if n else None, "eig_mean": float(eig.mean()) if n else None, "eig_max": float(eig.max()) if n else None,
            "spread_mean": float(spread.mean()) if n else None, "spread_p10": float(np.percentile(spread, 10)) if n else None,
            "n_optimal_mean": float(n_opt.mean()) if len(n_opt) else None, "chance_top1": float((n_opt / K).mean()) if len(n_opt) else None,
            "tokens": toks, "sha256": __import__("s3b_common").sha256_file(path), "policies": sorted({r.get("policy") for r in rows})}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(STAGE3B, "docs", "dataset_qc.md"))
    ap.add_argument("--no-tokens", action="store_true", dest="no_tokens")
    args = ap.parse_args(argv)
    tok = None
    if not args.no_tokens:
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct", local_files_only=True)
        except Exception as e:  # noqa: BLE001
            print("tokenizer unavailable:", e)
    files = sorted(glob.glob(os.path.join(STAGE3B, "data", "source", "*", "*.jsonl")) + glob.glob(os.path.join(STAGE3B, "data", "eval", "*", "bank.jsonl")))
    files = [f for f in files if "/smoke/" not in f]
    L = ["# Stage 3b dataset QC", "", f"Generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')}.  Low-contrast = EIG spread < 1e-3 (excluded from training and the primary metrics).  "
         "Position balance: hard-target letter counts on the contrast sets (chi-square vs uniform, 7 df; 14.07 = p 0.05).", "",
         "| File | n | low-contrast | contrast | hard-target counts A..H | chi2 | dup | illegal | EIG min / mean / max | spread mean / p10 | mean #optimal | chance Top-1 | tokens mean / p95 / max (sampled) |",
         "|---|---:|---:|---:|---|---:|---:|---:|---|---|---:|---:|---|"]
    all_q = []
    for f in files:
        q = qc_file(f, tok)
        all_q.append(q)
        t = q["tokens"]
        L.append(f"| {os.path.relpath(f, STAGE3B)} | {q['n']} | {q['n_low_contrast']} | {q['n_contrast']} | {q['hard_position_counts']} | {q['chi2_vs_uniform_7df']:.1f} | {q['duplicates']} | {q['illegal']} | "
                 f"{q['eig_min']:.3g} / {q['eig_mean']:.3f} / {q['eig_max']:.3f} | {q['spread_mean']:.3f} / {q['spread_p10']:.3g} | {q['n_optimal_mean']:.2f} | {q['chance_top1']:.3f} | "
                 + (f"{t['mean']:.0f} / {t['p95']:.0f} / {t['max']} ({t['sampled']})" if t else "–") + " |")
    L += ["", "No label field (eig_raw / eig_z / teacher_soft / optimal_ids / hard_target) appears in any prompt (asserted per example).", ""]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w").write("\n".join(L))
    json.dump(all_q, open(os.path.splitext(args.out)[0] + ".json", "w"), indent=1)
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
