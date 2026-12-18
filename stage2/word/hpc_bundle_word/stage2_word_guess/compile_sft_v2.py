"""v2 SFT compile / validate / report (letter-level scratchpad; proposal §2-3).  The frozen v1 master traces are the ONLY
input; nothing is regenerated.  The v1 compiler (compile_sft.py) is hash-frozen and untouched.

    python stage2_word_guess/compile_sft_v2.py --compile [--traces-dir ...] [--out-dir ...]
    python stage2_word_guess/compile_sft_v2.py --validate

Datasets (train + val only): sft/word_sft_v2/elbo_eig/, elbo_random/, exact_eig/   variant "scratchpad_v2".
Validation re-derives every transcript from its trace (byte equality) and then, from the MESSAGES ALONE (no trace),
rebuilds the history and checks per assistant turn: turn 1 = spelled vocabulary + attempt; turn >= 2 = the feedback line
pairs the previous attempt's letters with the previous user feedback, the check line visits exactly the previous
candidates line with verdict ok <=> consistent under the exact two-pass rule and reason == check_reason, the candidates
line == the 'ok' words == the brute-force consistent set; no official word; the final guess is the secret; and (with a
tokenizer) no dialogue exceeds MAX_SEQ_LENGTH tokens.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from typing import Dict, List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from common import SFT_DIR, TEACHERS, TRACES_DIR, read_jsonl, sha256_file, write_json_atomic, write_jsonl, write_text_atomic  # noqa: E402
from compile_sft import _tokenizer  # noqa: E402  (frozen v1 helper, import only)
from feedback import COLOR_NAMES, encode, wordle_feedback  # noqa: E402
from master_traces import consistent_set, trace_path  # noqa: E402
from sft_format import instruction_message, parse_attempt  # noqa: E402
from sft_format_v2 import (COMPILER_VERSION_V2, SFT_SCHEMA_VERSION_V2, VARIANT_V2, build_messages_v2, check_reason,  # noqa: E402
                           expected_message_count, feedback_ints_from_text, parse_candidates_v2, parse_check_line,
                           parse_feedback_line, split_scratchpad_v2)
from sft_format import template_info  # noqa: E402
from word_pool import official_words  # noqa: E402

SFT_DIR_V2 = os.path.join(os.path.dirname(SFT_DIR), "word_sft_v2")
DATASETS_V2 = [(t, VARIANT_V2, t) for t in TEACHERS]          # (teacher, variant, dataset name)
SFT_SPLITS = ("train", "val")
MAX_SEQ_LENGTH = 4096            # v2 training max_seq_length (v1: 2048); ELBO+Random v2 dialogues reach ~2 300 tokens


def compile_record_v2(trace: dict, template_sha: str) -> dict:
    turns = [{"candidates_before": t["candidates_before"], "guess": t["guess"], "feedback_text": t["feedback_text"], "solved": True}
             for t in trace["turns"]]
    msgs = build_messages_v2(trace["wordle_vocab"], turns)
    assert len(msgs) == expected_message_count(trace["attempts"])
    return {"schema_version": SFT_SCHEMA_VERSION_V2, "compiler_version": COMPILER_VERSION_V2, "variant": VARIANT_V2, "teacher": trace["teacher"],
            "split": trace["split"], "episode_id": trace["episode_id"], "bank_idx": trace["bank_idx"], "vocab_group_id": trace["vocab_group_id"],
            "prompt_template_sha256": template_sha, "n_attempts": trace["attempts"], "n_messages": len(msgs), "messages": msgs}


def compile_all_v2(traces_dir: str = TRACES_DIR, out_dir: str = SFT_DIR_V2, log=print) -> None:
    tpl = template_info()
    for teacher, variant, name in DATASETS_V2:
        ddir = os.path.join(out_dir, name)
        os.makedirs(ddir, exist_ok=True)
        man = {"schema_version": SFT_SCHEMA_VERSION_V2, "compiler_version": COMPILER_VERSION_V2, "dataset": name, "teacher": teacher,
               "variant": variant, "prompt_template_sha256": tpl["template_sha256"], "instruction_file_sha256": tpl["instruction_file_sha256"],
               "splits": {}}
        for split in SFT_SPLITS:
            recs = [compile_record_v2(tr, tpl["template_sha256"]) for tr in read_jsonl(trace_path(teacher, split, traces_dir))]
            path = os.path.join(ddir, f"{split}.jsonl")
            write_jsonl(path, recs)
            man["splits"][split] = {"path": f"{split}.jsonl", "n": len(recs), "sha256": sha256_file(path), "source_trace": f"{teacher}/{split}.jsonl"}
            log(f"[compile_v2] {name}/{split}: {len(recs)} dialogues")
        write_json_atomic(os.path.join(ddir, "manifest.json"), man)


def _check_turns(vocab: List[str], secret: str, msgs: List[dict], episode_id: str) -> Dict[str, list]:
    """Independent check from the messages alone; raises AssertionError with the episode id on the first violation."""
    n_cand, n_check = [], []
    hist = []                       # [(guess, code)]
    prev_words = prev_guess = prev_fb = None
    for k in range(1, len(msgs), 2):
        a = msgs[k]
        assert a["role"] == "assistant", episode_id
        sp = split_scratchpad_v2(a["content"])
        guess = parse_attempt(sp["action"])
        assert guess in vocab and sp["action"] == f"<attempt>{guess}</attempt>", (episode_id, k)
        assert sp["candidates"] is not None, (episode_id, k, "candidates line missing")
        cands = parse_candidates_v2(sp["candidates"])
        exact = [vocab[i] for i in consistent_set(vocab, hist)]
        assert cands == exact, (episode_id, k, "written candidates != consistent set")
        if k == 1:
            assert sp["feedback"] is None and sp["check"] is None, (episode_id, "turn 1 must not carry feedback/check")
            assert cands == list(vocab), (episode_id, "turn 1 candidates must be the vocabulary")
        else:
            assert sp["feedback"] is not None and sp["check"] is not None, (episode_id, k, "feedback/check line missing")
            pairs = parse_feedback_line(sp["feedback"])
            assert pairs == [(prev_guess[i], COLOR_NAMES[prev_fb[i]]) for i in range(5)], (episode_id, k, "feedback line != previous guess x feedback")
            entries = parse_check_line(sp["check"])
            assert [w for w, _, _ in entries] == prev_words, (episode_id, k, "check line does not visit the previous candidates")
            code = encode(prev_fb)
            for w, reason, verdict in entries:
                cons = encode(wordle_feedback(w, prev_guess)) == code
                assert (verdict == "ok") == cons, (episode_id, k, w, "verdict != exact rule")
                assert reason == check_reason(w, prev_guess, prev_fb), (episode_id, k, w, "reason differs")
            assert [w for w, _, v in entries if v == "ok"] == cands, (episode_id, k, "ok words != candidates")
            n_check.append(len(entries))
        n_cand.append(len(cands))
        if k + 1 < len(msgs):
            u = msgs[k + 1]
            assert u["role"] == "user", episode_id
            fb = feedback_ints_from_text(u["content"])
            assert list(fb) == list(wordle_feedback(secret, guess)), (episode_id, k, "feedback message != environment")
            hist.append((guess, encode(fb)))
            prev_words, prev_guess, prev_fb = cands, guess, fb
        else:
            assert guess == secret, (episode_id, "the final assistant turn must be the solving guess")
    return {"n_cand": n_cand, "n_check": n_check}


def validate_dataset_v2(name: str, teacher: str, traces_dir: str = TRACES_DIR, out_dir: str = SFT_DIR_V2, tok=None) -> dict:
    off = set(official_words()["words"])
    tpl = template_info()
    ddir = os.path.join(out_dir, name)
    man = json.load(open(os.path.join(ddir, "manifest.json")))
    assert man["dataset"] == name and man["teacher"] == teacher and man["variant"] == VARIANT_V2 and man["schema_version"] == SFT_SCHEMA_VERSION_V2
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
        lengths, n_cand_words, n_check_entries = [], [], []
        for r, tr in zip(recs, traces):
            want = compile_record_v2(tr, tpl["template_sha256"])
            if r != want:
                hard.append(f"{name}/{split}/{r['episode_id']}: record differs from a fresh compile")
                break
            vocab, secret = tr["wordle_vocab"], tr["secret_word"]
            msgs = r["messages"]
            assert msgs[0]["role"] == "user" and msgs[0]["content"] == instruction_message(vocab)
            assert not (set(vocab) & off), "official word in a synthetic vocabulary"
            try:
                c = _check_turns(vocab, secret, msgs, r["episode_id"])
            except AssertionError as e:  # noqa: PERF203
                hard.append(f"{name}/{split}: {e}")
                break
            n_cand_words += c["n_cand"]
            n_check_entries += c["n_check"]
            if tok is not None:
                lengths.append(len(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)))
        st = {"n": len(recs), "attempts_mean": float(np.mean([r["n_attempts"] for r in recs])),
              "attempts_hist": dict(sorted(collections.Counter(r["n_attempts"] for r in recs).items())),
              "messages_mean": float(np.mean([r["n_messages"] for r in recs])), "messages_max": int(max(r["n_messages"] for r in recs)),
              "candidate_words_per_turn_mean": (float(np.mean(n_cand_words)) if n_cand_words else None),
              "check_entries_per_turn_mean": (float(np.mean(n_check_entries)) if n_check_entries else None)}
        if lengths:
            st.update(tokens_mean=float(np.mean(lengths)), tokens_p99=float(np.percentile(lengths, 99)), tokens_max=int(max(lengths)),
                      n_over_max_seq=int(sum(l > MAX_SEQ_LENGTH for l in lengths)))
            if st["n_over_max_seq"]:
                hard.append(f"{name}/{split}: {st['n_over_max_seq']} dialogues exceed {MAX_SEQ_LENGTH} tokens")
        stats[split] = st
    return {"dataset": name, "teacher": teacher, "variant": VARIANT_V2, "stats": stats, "hard_fail": hard, "status": "PASS" if not hard else "FAIL"}


def validate_all_v2(traces_dir: str = TRACES_DIR, out_dir: str = SFT_DIR_V2) -> dict:
    tok = _tokenizer()
    out = {"schema_version": SFT_SCHEMA_VERSION_V2, "max_seq_length": MAX_SEQ_LENGTH, "tokenizer": (tok.name_or_path if tok is not None else None), "datasets": {}}
    for teacher, _variant, name in DATASETS_V2:
        out["datasets"][name] = validate_dataset_v2(name, teacher, traces_dir, out_dir, tok)
    out["status"] = "PASS" if all(d["status"] == "PASS" for d in out["datasets"].values()) else "FAIL"
    return out


def report_text_v2(v: dict) -> str:
    L = ["# SFT dataset QC report (word_sft_v2, letter-level scratchpad)", "",
         f"status: **{v['status']}** | max_seq_length {v['max_seq_length']} | tokenizer {v['tokenizer'] or 'unavailable (token stats skipped)'}", "",
         "| dataset | teacher | variant | split | dialogues | mean attempts | mean messages | max messages | candidate words / turn | check entries / turn | tokens mean | tokens p99 | tokens max | > max_seq |",
         "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, d in v["datasets"].items():
        for split, s in d["stats"].items():
            cw = f"{s['candidate_words_per_turn_mean']:.1f}" if s.get("candidate_words_per_turn_mean") is not None else "n/a"
            ce = f"{s['check_entries_per_turn_mean']:.1f}" if s.get("check_entries_per_turn_mean") is not None else "n/a"
            tk = (f"{s['tokens_mean']:.0f} | {s['tokens_p99']:.0f} | {s['tokens_max']} | {s['n_over_max_seq']}") if "tokens_max" in s else "n/a | n/a | n/a | n/a"
            L.append(f"| {name} | {d['teacher']} | {d['variant']} | {split} | {s['n']} | {s['attempts_mean']:.3f} | {s['messages_mean']:.2f} | {s['messages_max']} | {cw} | {ce} | {tk} |")
        for h in d["hard_fail"]:
            L.append(f"- **FAIL** {h}")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--traces-dir", default=TRACES_DIR, dest="traces_dir")
    ap.add_argument("--out-dir", default=SFT_DIR_V2, dest="out_dir")
    args = ap.parse_args(argv)
    if args.compile:
        compile_all_v2(args.traces_dir, args.out_dir)
    if args.validate:
        v = validate_all_v2(args.traces_dir, args.out_dir)
        write_json_atomic(os.path.join(args.out_dir, "qc.json"), v)
        write_text_atomic(os.path.join(args.out_dir, "report.md"), report_text_v2(v))
        print(report_text_v2(v))
        return 0 if v["status"] == "PASS" else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
