"""D1: the synthetic word pool = the Wordle answer list minus the 400 official secret words (plan revision 2).

    python stage2_word_guess/word_pool.py            # builds data/word_guess_stage2/word_pool/pool.json (+ report.md)

Measured on 2026-09-14 (data/word_pool/SOURCES.md): 382/400 official words are answer-list words; the answer list minus
the official words (1 933 words) matches the official letter statistics far better than the 14 855-word NYT list.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from typing import Dict, List, Set

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from common import (OFFICIAL_MANIFEST, STAGE2_DATA_DIR, WORD_LENGTH, WORD_POOL_DIR, sha256_file, sha256_obj,  # noqa: E402
                    write_json_atomic, write_text_atomic)

ANSWERS_FILE = os.path.join(WORD_POOL_DIR, "wordle-answers-alphabetical.txt")
ALLOWED_FILE = os.path.join(WORD_POOL_DIR, "wordle-allowed-guesses.txt")
NYT_FILE = os.path.join(WORD_POOL_DIR, "valid-wordle-words.txt")
EXPECTED_ANSWERS_SHA256 = "5209b35f823f8b80f0404f863bd80df06d6a966c6eb1016d69f38badc6eed5d0"
POOL_OUT_DIR = os.path.join(STAGE2_DATA_DIR, "word_pool")
POOL_PATH = os.path.join(POOL_OUT_DIR, "pool.json")
POOL_SOURCE = "wordle_answers_minus_official"


def load_word_list(path: str) -> List[str]:
    words = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            w = line.strip().upper()
            if w:
                if len(w) != WORD_LENGTH or not w.isalpha():
                    raise ValueError(f"{path}: not a five-letter alphabetic word: {w!r}")
                words.add(w)
    return sorted(words)


def official_words(manifest_path: str = OFFICIAL_MANIFEST) -> Dict[str, object]:
    with open(manifest_path) as f:
        m = json.load(f)
    secrets = [r["secret_word"].upper() for r in m["rows"]]
    vocabs = [tuple(w.upper() for w in r["wordle_vocab"]) for r in m["rows"]]
    words = set(secrets)
    for v in vocabs:
        words |= set(v)
    return {"words": sorted(words), "vocab_sets": {frozenset(v) for v in vocabs}, "manifest_sha256": m["manifest_sha256"]}


def letter_stats(words: List[str]) -> dict:
    n = len(words)
    rep = sum(len(set(w)) < WORD_LENGTH for w in words) / n if n else float("nan")
    lf = collections.Counter(c for w in words for c in w)
    tot = sum(lf.values()) or 1
    freq = {c: lf[c] / tot for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"}
    vowels = sum(freq[c] for c in "AEIOU")
    return {"n": n, "repeated_letter_rate": rep, "vowel_share": vowels, "letter_freq": freq}


def l1_letter_distance(a: dict, b: dict) -> float:
    return float(sum(abs(a["letter_freq"][c] - b["letter_freq"][c]) for c in a["letter_freq"]))


def build_pool(answers_file: str = ANSWERS_FILE, manifest_path: str = OFFICIAL_MANIFEST) -> dict:
    sha = sha256_file(answers_file)
    if sha != EXPECTED_ANSWERS_SHA256:
        raise RuntimeError(f"STOP: {answers_file} sha256 {sha[:16]}... != pinned {EXPECTED_ANSWERS_SHA256[:16]}...")
    answers = load_word_list(answers_file)
    off = official_words(manifest_path)
    off_set: Set[str] = set(off["words"])
    pool = [w for w in answers if w not in off_set]
    assert not (set(pool) & off_set)
    st_pool, st_off = letter_stats(pool), letter_stats(off["words"])
    return {"pool_source": POOL_SOURCE, "answers_file": os.path.basename(answers_file), "answers_file_sha256": sha,
            "n_answers": len(answers), "n_official_words": len(off_set), "n_official_in_answers": len(off_set & set(answers)),
            "official_manifest_rows_sha256": off["manifest_sha256"], "n_pool": len(pool), "pool": pool,
            "pool_sha256": sha256_obj(pool), "stats": {"pool": st_pool, "official": st_off,
                                                       "l1_letter_distance_pool_vs_official": l1_letter_distance(st_pool, st_off)}}


def load_pool(path: str = POOL_PATH, verify: bool = True) -> dict:
    with open(path) as f:
        p = json.load(f)
    if verify:
        assert sha256_obj(p["pool"]) == p["pool_sha256"], "pool file modified"
        assert p["pool_source"] == POOL_SOURCE
    return p


def report_text(p: dict) -> str:
    s = p["stats"]
    L = ["# Word pool report (D1)", "",
         f"source = {p['pool_source']}: `{p['answers_file']}` (sha256 {p['answers_file_sha256'][:16]}...) minus the {p['n_official_words']} official words",
         f"answers {p['n_answers']} | official words in the answer list {p['n_official_in_answers']} | pool {p['n_pool']} | pool sha256 {p['pool_sha256'][:16]}...", "",
         "| set | n | repeated-letter rate | vowel share | L1 letter-frequency distance to official |", "|---|---:|---:|---:|---:|",
         f"| official 400 | {s['official']['n']} | {s['official']['repeated_letter_rate']:.3f} | {s['official']['vowel_share']:.3f} | 0.000 |",
         f"| pool | {s['pool']['n']} | {s['pool']['repeated_letter_rate']:.3f} | {s['pool']['vowel_share']:.3f} | {s['l1_letter_distance_pool_vs_official']:.3f} |", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=POOL_PATH)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    if os.path.exists(args.out) and not args.force:
        p = load_pool(args.out)
        print(f"pool exists: {p['n_pool']} words, sha256 {p['pool_sha256'][:16]}... ({args.out})")
        return 0
    p = build_pool()
    write_json_atomic(args.out, p)
    write_text_atomic(os.path.join(os.path.dirname(args.out), "report.md"), report_text(p))
    print(report_text(p))
    return 0


if __name__ == "__main__":
    sys.exit(main())
