"""D3: master traces -- the three teachers rolled out on every bank episode (CPU pool), QC and report.

    python stage2_word_guess/master_traces.py --generate [--teachers elbo_eig ...] [--splits train ...] [--workers 32]
    python stage2_word_guess/master_traces.py --validate
    python stage2_word_guess/master_traces.py --report

Output: data/word_guess_stage2/master_traces/<teacher>/<split>.jsonl (bank metadata + teacher_adapter.rollout body),
<teacher>/manifest.json, master_traces/report.md.  Resumable per (teacher, split) file.
QC (validate): legality, no repeated guesses, solved <= 40, candidates == brute-force consistent set, secret always a
candidate, first guess identical across the 40 secrets of a vocabulary (deterministic teachers), ELBO support == exact
set on >= 99.9 % of turns (hard), teacher quality vs the Stage-1 official means (soft, recorded), identical-sequence
rate ELBO+EIG vs Exact Bayes+EIG (recorded; plan D3).
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from multiprocessing import Pool
from typing import Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from common import (ELBO_SUPPORT_THRESHOLD, MAX_TURNS, SPLITS, TEACHERS, TRACES_DIR, read_jsonl, sha256_file, sha256_obj,  # noqa: E402
                    write_json_atomic, write_jsonl, write_text_atomic)
from episode_bank import load_bank  # noqa: E402
from feedback import ALL_GREEN_CODE, encode, wordle_feedback  # noqa: E402
from teacher_adapter import TEACHER_CONFIG, TRACE_SCHEMA, rollout  # noqa: E402

STAGE1_OFFICIAL_MEAN_ATTEMPTS = {"elbo_eig": 2.292, "elbo_random": 3.085, "exact_eig": 2.292}     # Stage-1 report section 5
QUALITY_TOL = 0.3
SUPPORT_AGREEMENT_MIN = 0.999
BANK_FIELDS = ("episode_id", "bank_idx", "split", "vocab_idx", "secret_idx", "vocab_group_id", "wordle_vocab", "secret_word")


def _worker(job):
    row, teacher, seed = job
    import torch
    torch.set_num_threads(1)
    body = rollout(row["wordle_vocab"], row["secret_word"], teacher, int(row["bank_idx"]), seed, TEACHER_CONFIG)
    rec = {k: row[k] for k in BANK_FIELDS}
    rec.update(body)
    return rec


def trace_path(teacher: str, split: str, traces_dir: str = TRACES_DIR) -> str:
    return os.path.join(traces_dir, teacher, f"{split}.jsonl")


def generate(rows: List[dict], teacher: str, split: str, workers: int = 8, seed: int = 0, traces_dir: str = TRACES_DIR,
             log=print) -> str:
    path = trace_path(teacher, split, traces_dir)
    rows = [r for r in rows if r["split"] == split]
    if os.path.exists(path):
        have = read_jsonl(path)
        if len(have) == len(rows) and [r["episode_id"] for r in have] == [r["episode_id"] for r in rows]:
            log(f"[traces] {teacher}/{split}: exists ({len(have)} episodes) -> skip")
            return path
    t0 = time.time()
    with Pool(workers) as pool:
        recs = pool.map(_worker, [(r, teacher, seed) for r in rows], chunksize=8)
    write_jsonl(path, recs)
    log(f"[traces] {teacher}/{split}: {len(recs)} episodes in {time.time() - t0:.0f}s -> {path}")
    return path


def consistent_set(vocab: List[str], history: List[tuple]) -> List[int]:
    """Brute force: vocabulary indices consistent with every (guess, feedback code) so far."""
    out = []
    for k, w in enumerate(vocab):
        if all(encode(wordle_feedback(w, g)) == code for g, code in history):
            out.append(k)
    return out


def validate_trace(rec: dict, bank_row: dict) -> dict:
    """Hard assertions for one trace; returns per-episode QC numbers."""
    assert rec["schema_version"] == TRACE_SCHEMA and rec["teacher"] in TEACHERS
    for k in BANK_FIELDS:
        assert rec[k] == bank_row[k], (k, rec["episode_id"])
    vocab, secret = rec["wordle_vocab"], rec["secret_word"]
    turns = rec["turns"]
    assert rec["solved"] and 1 <= rec["attempts"] == len(turns) <= MAX_TURNS, rec["episode_id"]
    guesses = [t["guess"] for t in turns]
    assert len(set(guesses)) == len(guesses), f"{rec['episode_id']}: repeated guess"
    assert all(g in vocab for g in guesses)
    assert guesses[-1] == secret and turns[-1]["feedback_code"] == ALL_GREEN_CODE
    hist = []
    n_sup = n_sup_eq = 0
    for t in turns:
        assert vocab[t["action_idx"]] == t["guess"]
        fb = wordle_feedback(secret, t["guess"])
        assert list(fb) == t["feedback"] and encode(fb) == t["feedback_code"], f"{rec['episode_id']}: feedback mismatch"
        cs = consistent_set(vocab, hist)
        assert t["candidates_before"] == cs, f"{rec['episode_id']} turn {t['turn']}: candidates != consistent set"
        assert vocab.index(secret) in cs
        assert t["guess_in_candidates"] == (t["action_idx"] in cs)
        if t["elbo_support_before"] is not None:
            n_sup += 1
            n_sup_eq += int(t["elbo_support_equals_exact"])
        hist.append((t["guess"], t["feedback_code"]))
    return {"attempts": rec["attempts"], "n_support": n_sup, "n_support_eq": n_sup_eq, "first_guess": guesses[0],
            "eig_opt": [bool(t["exact_eig_optimal"]) for t in turns], "regret": [float(t["exact_eig_regret"]) for t in turns],
            "n_cand_after_first": (turns[0].get("n_candidates_after") if len(turns) > 1 else 1), "commit": rec["commit_turn"] is not None,
            "guesses": guesses}


def validate_all(traces_dir: str = TRACES_DIR, teachers=TEACHERS, splits=SPLITS, bank_rows: Optional[List[dict]] = None) -> dict:
    rows = bank_rows if bank_rows is not None else load_bank()
    by_id = {r["episode_id"]: r for r in rows}
    out = {"teachers": {}, "hard_fail": [], "soft_warn": []}
    seqs: Dict[str, Dict[str, list]] = {}
    for teacher in teachers:
        tstats = {}
        seqs[teacher] = {}
        for split in splits:
            recs = read_jsonl(trace_path(teacher, split, traces_dir))
            want = [r["episode_id"] for r in rows if r["split"] == split]
            if [r["episode_id"] for r in recs] != want:
                out["hard_fail"].append(f"{teacher}/{split}: episode ids differ from the bank split")
                continue
            q = [validate_trace(r, by_id[r["episode_id"]]) for r in recs]
            first_by_vocab = collections.defaultdict(set)
            for r, qq in zip(recs, q):
                first_by_vocab[r["vocab_idx"]].add(qq["first_guess"])
                seqs[teacher][r["episode_id"]] = qq["guesses"]
            att = [x["attempts"] for x in q]
            n_sup, n_eq = sum(x["n_support"] for x in q), sum(x["n_support_eq"] for x in q)
            agree = (n_eq / n_sup) if n_sup else None
            s = {"n": len(q), "mean_attempts": float(np.mean(att)), "median_attempts": float(np.median(att)),
                 "success_at_3": float(np.mean([a <= 3 for a in att])), "success_at_5": float(np.mean([a <= 5 for a in att])),
                 "max_attempts": int(max(att)), "attempts_hist": dict(sorted(collections.Counter(att).items())),
                 "first_guess_identical_per_vocab": all(len(v) == 1 for v in first_by_vocab.values()),
                 "elbo_support_agreement": agree, "n_support_turns": n_sup,
                 "exact_eig_optimal_rate": float(np.mean([b for x in q for b in x["eig_opt"]])),
                 "mean_exact_eig_regret": float(np.mean([b for x in q for b in x["regret"]])),
                 "mean_candidates_after_first_guess": float(np.mean([x["n_cand_after_first"] for x in q])),
                 "commit_rate": float(np.mean([x["commit"] for x in q]))}
            if teacher != "elbo_random" and not s["first_guess_identical_per_vocab"]:
                out["hard_fail"].append(f"{teacher}/{split}: first guess differs across the secrets of a vocabulary (leakage)")
            if agree is not None and agree < SUPPORT_AGREEMENT_MIN:
                out["hard_fail"].append(f"{teacher}/{split}: ELBO support agreement {agree:.4f} < {SUPPORT_AGREEMENT_MIN}")
            ref = STAGE1_OFFICIAL_MEAN_ATTEMPTS[teacher]
            if abs(s["mean_attempts"] - ref) > QUALITY_TOL:
                out["soft_warn"].append(f"{teacher}/{split}: mean attempts {s['mean_attempts']:.3f} vs Stage-1 official {ref} (tol {QUALITY_TOL})")
            tstats[split] = s
        out["teachers"][teacher] = tstats
    if "elbo_eig" in seqs and "exact_eig" in seqs and seqs["elbo_eig"]:
        ids = sorted(set(seqs["elbo_eig"]) & set(seqs["exact_eig"]))
        same = sum(seqs["elbo_eig"][i] == seqs["exact_eig"][i] for i in ids)
        out["identical_sequence_rate_elbo_eig_vs_exact_eig"] = same / len(ids) if ids else None
        out["n_identical_sequences"] = same
        out["n_compared_sequences"] = len(ids)
    out["status"] = "PASS" if not out["hard_fail"] else "FAIL"
    return out


def write_manifests(traces_dir: str = TRACES_DIR, teachers=TEACHERS, splits=SPLITS) -> None:
    for teacher in teachers:
        files = {split: trace_path(teacher, split, traces_dir) for split in splits}
        m = {"schema_version": TRACE_SCHEMA, "teacher": teacher, "teacher_config": TEACHER_CONFIG, "seed": 0,
             "elbo_support_threshold": ELBO_SUPPORT_THRESHOLD,
             "files": {s: {"path": os.path.relpath(p, traces_dir), "sha256": sha256_file(p), "n": sum(1 for _ in open(p))} for s, p in files.items()}}
        write_json_atomic(os.path.join(traces_dir, teacher, "manifest.json"), m)


def report_text(v: dict) -> str:
    L = ["# Master-trace QC report (D3)", "", f"status: **{v['status']}**", ""]
    if v["hard_fail"]:
        L += ["Hard failures:"] + [f"- {x}" for x in v["hard_fail"]] + [""]
    if v["soft_warn"]:
        L += ["Soft warnings (recorded, not blocking):"] + [f"- {x}" for x in v["soft_warn"]] + [""]
    L += ["| teacher | split | n | mean attempts | median | Success@3 | Success@5 | max | first guess identical per vocab | ELBO support == exact | exact-EIG optimal | mean regret (nats) | candidates after guess 1 | commit rate |",
          "|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|"]
    for t, ss in v["teachers"].items():
        for split, s in ss.items():
            ag = "n/a" if s["elbo_support_agreement"] is None else f"{s['elbo_support_agreement']:.4f}"
            L.append(f"| {t} | {split} | {s['n']} | {s['mean_attempts']:.3f} | {s['median_attempts']:.0f} | {s['success_at_3']:.3f} | {s['success_at_5']:.3f} | {s['max_attempts']} | "
                     f"{s['first_guess_identical_per_vocab']} | {ag} | {s['exact_eig_optimal_rate']:.3f} | {s['mean_exact_eig_regret']:.4f} | {s['mean_candidates_after_first_guess']:.2f} | {s['commit_rate']:.3f} |")
    if v.get("identical_sequence_rate_elbo_eig_vs_exact_eig") is not None:
        L += ["", f"ELBO+EIG vs Exact Bayes+EIG: identical guess sequences on {v['n_identical_sequences']} / {v['n_compared_sequences']} episodes "
              f"({v['identical_sequence_rate_elbo_eig_vs_exact_eig']:.4f}); plan D3: > 0.99 -> the Exact-Bayes student is a training-noise replicate of the ELBO+EIG student."]
    L += ["", f"Stage-1 official reference means (attempts): {STAGE1_OFFICIAL_MEAN_ATTEMPTS} (soft tolerance {QUALITY_TOL}).", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--teachers", nargs="+", default=list(TEACHERS))
    ap.add_argument("--splits", nargs="+", default=list(SPLITS))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--traces-dir", default=TRACES_DIR, dest="traces_dir")
    args = ap.parse_args(argv)
    rows = load_bank()
    if args.generate:
        for teacher in args.teachers:
            for split in args.splits:
                generate(rows, teacher, split, args.workers, traces_dir=args.traces_dir)
        write_manifests(args.traces_dir, args.teachers, args.splits)
    if args.validate or args.report:
        v = validate_all(args.traces_dir, args.teachers, args.splits, rows)
        write_json_atomic(os.path.join(args.traces_dir, "qc.json"), v)
        write_text_atomic(os.path.join(args.traces_dir, "report.md"), report_text(v))
        print(report_text(v))
        return 0 if v["status"] == "PASS" else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
