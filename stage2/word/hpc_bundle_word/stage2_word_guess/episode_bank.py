"""D2: the synthetic episode bank -- 110 vocabularies x 40 secrets = 4 400 episodes, split BY VOCABULARY
90 / 10 / 10 -> train 3 600 / val 400 / synthetic_test 400 (plan revision 2, sections 3 and 5).

    python stage2_word_guess/episode_bank.py               # generate + validate + report -> data/word_guess_stage2/episode_bank_main/
    python stage2_word_guess/episode_bank.py --validate    # re-validate an existing bank

Every vocabulary = 40 distinct words drawn uniformly without replacement from the D1 pool (independently per
vocabulary, RandomState(seed)); every word of a vocabulary is the secret exactly once (as in the official rows).
Guarantees (asserted): no official word anywhere, no two vocabularies identical, no vocabulary equals an official one,
no vocabulary crosses splits.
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
from common import (BANK_DIR, MAX_TURNS, OFFICIAL_MANIFEST, SPLITS, VOCAB_SIZE, WORD_LENGTH, episode_id, read_jsonl,  # noqa: E402
                    sha256_obj, write_json_atomic, write_jsonl, write_text_atomic)
from word_pool import POOL_PATH, letter_stats, load_pool, official_words  # noqa: E402
from feedback import vocab_group_id  # noqa: E402  (stage1_word_guess)

BANK_SCHEMA = "word_guess_bank_v1"
N_VOCAB = {"train": 90, "val": 10, "synthetic_test": 10}
DEFAULT_SEED = 0


def generate_bank(pool: List[str], seed: int = DEFAULT_SEED, n_vocab: Dict[str, int] = None) -> List[dict]:
    n_vocab = dict(n_vocab or N_VOCAB)
    rng = np.random.RandomState(seed)
    pool = list(pool)
    rows, seen_sets = [], set()
    vocab_idx = 0
    for split in SPLITS:
        for _ in range(n_vocab[split]):
            while True:
                idx = rng.choice(len(pool), size=VOCAB_SIZE, replace=False)
                vocab = [pool[i] for i in idx]
                key = frozenset(vocab)
                if key not in seen_sets:                       # never identical to an earlier vocabulary (astronomically unlikely)
                    seen_sets.add(key)
                    break
            gid = vocab_group_id(vocab)
            for s, secret in enumerate(vocab):
                rows.append({"schema_version": BANK_SCHEMA, "episode_id": episode_id(split, vocab_idx, s), "bank_idx": len(rows),
                             "split": split, "vocab_idx": vocab_idx, "secret_idx": s, "vocab_group_id": gid,
                             "wordle_vocab": list(vocab), "secret_word": secret, "word_length": WORD_LENGTH, "max_turns": MAX_TURNS})
            vocab_idx += 1
    return rows


def validate_bank(rows: List[dict], pool: List[str], manifest_path: str = OFFICIAL_MANIFEST) -> dict:
    off = official_words(manifest_path)
    off_words, off_sets = set(off["words"]), off["vocab_sets"]
    pool_set = set(pool)
    by_vocab: Dict[int, List[dict]] = collections.defaultdict(list)
    for i, r in enumerate(rows):
        assert r["bank_idx"] == i, (i, r["bank_idx"])
        v = r["wordle_vocab"]
        assert len(v) == VOCAB_SIZE and len(set(v)) == VOCAB_SIZE, r["episode_id"]
        assert all(len(w) == WORD_LENGTH and w.isalpha() and w.isupper() for w in v), r["episode_id"]
        assert set(v) <= pool_set, f"{r['episode_id']}: word outside the pool"
        assert not (set(v) & off_words), f"{r['episode_id']}: official word in a synthetic vocabulary"
        assert frozenset(v) not in off_sets
        assert r["secret_word"] == v[r["secret_idx"]]
        assert vocab_group_id(v) == r["vocab_group_id"]
        assert r["split"] in SPLITS
        by_vocab[r["vocab_idx"]].append(r)
    splits_of_vocab = {}
    for vi, rs in by_vocab.items():
        assert len(rs) == VOCAB_SIZE, vi
        assert sorted(r["secret_word"] for r in rs) == sorted(rs[0]["wordle_vocab"]), "every word secret exactly once"
        assert len({tuple(r["wordle_vocab"]) for r in rs}) == 1
        assert len({r["split"] for r in rs}) == 1, f"vocabulary {vi} crosses splits"
        splits_of_vocab[vi] = rs[0]["split"]
    assert len({frozenset(rs[0]["wordle_vocab"]) for rs in by_vocab.values()}) == len(by_vocab), "identical vocabularies"
    counts = collections.Counter(splits_of_vocab.values())
    words_by_split = {s: set(w for r in rows if r["split"] == s for w in r["wordle_vocab"]) for s in SPLITS}
    all_words = [w for rs in by_vocab.values() for w in rs[0]["wordle_vocab"]]          # one slot per vocabulary word
    return {"n_rows": len(rows), "n_vocab": len(by_vocab), "vocab_per_split": dict(counts),
            "rows_per_split": {s: sum(r["split"] == s for r in rows) for s in SPLITS},
            "distinct_words_used": len(set(all_words)), "mean_uses_per_word": len(all_words) / max(1, len(set(all_words))),
            "word_overlap_train_val": len(words_by_split["train"] & words_by_split["val"]),
            "word_overlap_train_test": len(words_by_split["train"] & words_by_split["synthetic_test"]),
            "letter_stats_bank": letter_stats(sorted(set(all_words)))}


def bank_manifest(rows: List[dict], pool_info: dict, seed: int, summary: dict) -> dict:
    return {"schema_version": BANK_SCHEMA, "seed": seed, "pool_source": pool_info["pool_source"], "pool_sha256": pool_info["pool_sha256"],
            "n_pool": pool_info["n_pool"], "n_vocab": N_VOCAB, "vocab_size": VOCAB_SIZE, "max_turns": MAX_TURNS, "n_rows": len(rows),
            "rows_sha256": sha256_obj(rows), "vocab_group_ids": {s: sorted({r["vocab_group_id"] for r in rows if r["split"] == s}) for s in SPLITS},
            "summary": summary}


def load_bank(bank_dir: str = BANK_DIR, verify: bool = True) -> List[dict]:
    rows = read_jsonl(os.path.join(bank_dir, "bank.jsonl"))
    if verify:
        with open(os.path.join(bank_dir, "manifest.json")) as f:
            m = json.load(f)
        assert m["n_rows"] == len(rows) and sha256_obj(rows) == m["rows_sha256"], "bank rows were modified"
    return rows


def load_bank_split(split: str, bank_dir: str = BANK_DIR) -> List[dict]:
    assert split in SPLITS, split
    return [r for r in load_bank(bank_dir) if r["split"] == split]


def report_text(m: dict) -> str:
    s = m["summary"]
    ls = s["letter_stats_bank"]
    L = ["# Episode bank report (D2)", "",
         f"seed {m['seed']} | pool {m['pool_source']} ({m['n_pool']} words, sha256 {m['pool_sha256'][:16]}...) | rows sha256 {m['rows_sha256'][:16]}...",
         f"vocabularies {s['n_vocab']} ({s['vocab_per_split']}) x {m['vocab_size']} secrets = {s['n_rows']} episodes ({s['rows_per_split']})",
         f"distinct words used {s['distinct_words_used']} (mean {s['mean_uses_per_word']:.2f} uses per word); word overlap train/val {s['word_overlap_train_val']}, train/synthetic_test {s['word_overlap_train_test']} (allowed: no vocabulary crosses splits)",
         f"letter statistics of the bank words: repeated-letter rate {ls['repeated_letter_rate']:.3f}, vowel share {ls['vowel_share']:.3f}", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=BANK_DIR)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    pool_info = load_pool(POOL_PATH)
    bank_path = os.path.join(args.out, "bank.jsonl")
    if args.validate or (os.path.exists(bank_path) and not args.force):
        rows = load_bank(args.out)
        s = validate_bank(rows, pool_info["pool"])
        print(f"bank OK: {json.dumps({k: v for k, v in s.items() if k != 'letter_stats_bank'})}")
        return 0
    rows = generate_bank(pool_info["pool"], seed=args.seed)
    s = validate_bank(rows, pool_info["pool"])
    m = bank_manifest(rows, pool_info, args.seed, s)
    write_jsonl(bank_path, rows)
    write_json_atomic(os.path.join(args.out, "manifest.json"), m)
    write_text_atomic(os.path.join(args.out, "report.md"), report_text(m))
    print(report_text(m))
    return 0


if __name__ == "__main__":
    sys.exit(main())
