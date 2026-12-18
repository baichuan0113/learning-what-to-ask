"""SFT compile / validate / report (plan sections 3-4, D5-D6).

    python stage2_word_guess/compile_sft.py --compile [--traces-dir ...] [--out-dir ...]
    python stage2_word_guess/compile_sft.py --validate

Datasets (train + val only; synthetic_test is never compiled):
    sft/word_sft_v1/elbo_eig/, elbo_random/, exact_eig/          variant "scratchpad" (<candidates> + <attempt>)
    sft/word_sft_v1/elbo_eig_action_only/                        variant "action_only" (D6 ablation)
One record per teacher episode: the transcript of sft_format.build_messages (user instruction, assistant turns, feedback).
Validation re-derives every transcript from its trace (byte equality), parses the written candidates back and checks
them against an independent brute-force consistent set computed from the feedback messages alone, checks that user
messages after the instruction are colour strings only, that no official word occurs, and (when a tokenizer is
available) that no dialogue exceeds MAX_SEQ_LENGTH tokens.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from typing import Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from common import (DEFAULT_BASE_MODEL, SFT_DIR, TEACHERS, TRACES_DIR, base_model_ref, read_jsonl, sha256_file,  # noqa: E402
                    write_json_atomic, write_jsonl, write_text_atomic)
from feedback import COLOR_NAMES, encode, wordle_feedback  # noqa: E402
from master_traces import consistent_set, trace_path  # noqa: E402
from sft_format import (COMPILER_VERSION, SFT_SCHEMA_VERSION, VARIANTS, build_messages, expected_message_count,  # noqa: E402
                        instruction_message, parse_attempt, parse_candidates, split_scratchpad, template_info)
from word_pool import official_words  # noqa: E402

DATASETS = [("elbo_eig", "scratchpad", "elbo_eig"), ("elbo_random", "scratchpad", "elbo_random"), ("exact_eig", "scratchpad", "exact_eig"),
            ("elbo_eig", "action_only", "elbo_eig_action_only")]          # (teacher, variant, dataset name)
SFT_SPLITS = ("train", "val")
MAX_SEQ_LENGTH = 2048
COLOR_SET = set(COLOR_NAMES.values())


def compile_record(trace: dict, variant: str, template_sha: str) -> dict:
    turns = [{"candidates_before": t["candidates_before"], "guess": t["guess"], "feedback_text": t["feedback_text"], "solved": True}
             for t in trace["turns"]]
    msgs = build_messages(trace["wordle_vocab"], turns, variant)
    assert len(msgs) == expected_message_count(trace["attempts"])
    return {"schema_version": SFT_SCHEMA_VERSION, "compiler_version": COMPILER_VERSION, "variant": variant, "teacher": trace["teacher"],
            "split": trace["split"], "episode_id": trace["episode_id"], "bank_idx": trace["bank_idx"], "vocab_group_id": trace["vocab_group_id"],
            "prompt_template_sha256": template_sha, "n_attempts": trace["attempts"], "n_messages": len(msgs), "messages": msgs}


def compile_all(traces_dir: str = TRACES_DIR, out_dir: str = SFT_DIR, log=print) -> None:
    tpl = template_info()
    for teacher, variant, name in DATASETS:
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
            log(f"[sft] {name}/{split}: {len(recs)} dialogues")
        write_json_atomic(os.path.join(ddir, "manifest.json"), man)


def _tokenizer():
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(base_model_ref(DEFAULT_BASE_MODEL), local_files_only=True)
    except Exception as e:  # noqa: BLE001
        print(f"[sft] tokenizer unavailable ({e!r}); token statistics skipped (the training preflight asserts them)")
        return None


def validate_dataset(name: str, teacher: str, variant: str, traces_dir: str = TRACES_DIR, out_dir: str = SFT_DIR, tok=None) -> dict:
    off = set(official_words()["words"])
    tpl = template_info()
    ddir = os.path.join(out_dir, name)
    man = json.load(open(os.path.join(ddir, "manifest.json")))
    assert man["dataset"] == name and man["teacher"] == teacher and man["variant"] == variant
    assert man["prompt_template_sha256"] == tpl["template_sha256"], "prompt template changed since compile"
    stats: Dict[str, dict] = {}
    hard = []
    for split in SFT_SPLITS:
        recs = read_jsonl(os.path.join(ddir, f"{split}.jsonl"))
        traces = read_jsonl(trace_path(teacher, split, traces_dir))
        assert sha256_file(os.path.join(ddir, f"{split}.jsonl")) == man["splits"][split]["sha256"], "dataset file modified"
        if [r["episode_id"] for r in recs] != [t["episode_id"] for t in traces]:
            hard.append(f"{name}/{split}: episode order differs from the traces")
            continue
        lengths, sup_est, n_cand_words = [], [], []
        for r, tr in zip(recs, traces):
            want = compile_record(tr, variant, tpl["template_sha256"])
            if r != want:
                hard.append(f"{name}/{split}/{r['episode_id']}: record differs from a fresh compile")
                break
            vocab, secret = tr["wordle_vocab"], tr["secret_word"]
            msgs = r["messages"]
            assert msgs[0]["role"] == "user" and msgs[0]["content"] == instruction_message(vocab)
            assert not (set(vocab) & off), "official word in a synthetic vocabulary"
            hist = []
            for k in range(1, len(msgs), 2):
                a = msgs[k]
                assert a["role"] == "assistant"
                sp = split_scratchpad(a["content"])
                guess = parse_attempt(sp["action"])
                assert guess in vocab and sp["action"] == f"<attempt>{guess}</attempt>"
                cs = consistent_set(vocab, hist)
                if variant == "scratchpad":
                    cands = parse_candidates(sp["candidates"])
                    assert cands == [vocab[i] for i in cs], f"{r['episode_id']}: written candidates != consistent set"
                    n_cand_words.append(len(cands))
                else:
                    assert sp["candidates"] is None
                if k + 1 < len(msgs):
                    u = msgs[k + 1]
                    assert u["role"] == "user"
                    parts = [p.strip() for p in u["content"].split(",")]
                    assert len(parts) == 5 and set(parts) <= COLOR_SET, "feedback message must be five colour names"
                    fb = wordle_feedback(secret, guess)
                    assert u["content"] == ", ".join(COLOR_NAMES[int(y)] for y in fb)
                    hist.append((guess, encode(fb)))
                else:
                    assert guess == secret, "the final assistant turn must be the solving guess"
            if tok is not None:
                lengths.append(len(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)))
        st = {"n": len(recs), "attempts_mean": float(np.mean([r["n_attempts"] for r in recs])),
              "attempts_hist": dict(sorted(collections.Counter(r["n_attempts"] for r in recs).items())),
              "messages_mean": float(np.mean([r["n_messages"] for r in recs])), "messages_max": int(max(r["n_messages"] for r in recs)),
              "candidate_words_per_turn_mean": (float(np.mean(n_cand_words)) if n_cand_words else None)}
        if lengths:
            st.update(tokens_mean=float(np.mean(lengths)), tokens_p99=float(np.percentile(lengths, 99)), tokens_max=int(max(lengths)),
                      n_over_max_seq=int(sum(l > MAX_SEQ_LENGTH for l in lengths)))
            if st["n_over_max_seq"]:
                hard.append(f"{name}/{split}: {st['n_over_max_seq']} dialogues exceed {MAX_SEQ_LENGTH} tokens")
        stats[split] = st
    return {"dataset": name, "teacher": teacher, "variant": variant, "stats": stats, "hard_fail": hard, "status": "PASS" if not hard else "FAIL"}


def validate_all(traces_dir: str = TRACES_DIR, out_dir: str = SFT_DIR) -> dict:
    tok = _tokenizer()
    res = {"datasets": {}, "status": "PASS", "max_seq_length": MAX_SEQ_LENGTH, "tokenizer": None if tok is None else base_model_ref(DEFAULT_BASE_MODEL)}
    for teacher, variant, name in DATASETS:
        v = validate_dataset(name, teacher, variant, traces_dir, out_dir, tok)
        res["datasets"][name] = v
        if v["status"] != "PASS":
            res["status"] = "FAIL"
    return res


def report_text(v: dict) -> str:
    L = ["# SFT dataset QC report (word_sft_v1)", "", f"status: **{v['status']}** | max_seq_length {v['max_seq_length']} | tokenizer {v['tokenizer'] or 'unavailable (token stats skipped)'}", "",
         "| dataset | teacher | variant | split | dialogues | mean attempts | mean messages | max messages | candidate words / turn | tokens mean | tokens p99 | tokens max | > max_seq |",
         "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, d in v["datasets"].items():
        for split, s in d["stats"].items():
            cw = "n/a" if s["candidate_words_per_turn_mean"] is None else f"{s['candidate_words_per_turn_mean']:.1f}"
            tk = (f"{s['tokens_mean']:.0f} | {s['tokens_p99']:.0f} | {s['tokens_max']} | {s['n_over_max_seq']}" if "tokens_max" in s else "n/a | n/a | n/a | n/a")
            L.append(f"| {name} | {d['teacher']} | {d['variant']} | {split} | {s['n']} | {s['attempts_mean']:.3f} | {s['messages_mean']:.2f} | {s['messages_max']} | {cw} | {tk} |")
        for h in d["hard_fail"]:
            L.append(f"- FAIL {h}")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--traces-dir", default=TRACES_DIR, dest="traces_dir")
    ap.add_argument("--out-dir", default=SFT_DIR, dest="out_dir")
    args = ap.parse_args(argv)
    if args.compile:
        compile_all(args.traces_dir, args.out_dir)
    if args.validate:
        v = validate_all(args.traces_dir, args.out_dir)
        write_json_atomic(os.path.join(args.out_dir, "qc.json"), v)
        write_text_atomic(os.path.join(args.out_dir, "report.md"), report_text(v))
        print(report_text(v))
        return 0 if v["status"] == "PASS" else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
