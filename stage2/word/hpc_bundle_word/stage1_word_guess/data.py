"""Official MTP Word Guess rows (plan section 3): frozen manifest built once from the pinned Hugging Face revision,
integrity audit, policy-safe views.

    python stage1_word_guess/data.py --build      # writes data/word_guess/official_test_manifest.json (once)
    python stage1_word_guess/data.py --audit      # re-runs the integrity audit on the frozen manifest

Global episode_id = row index in word_guess/test.jsonl (``key`` is NOT unique: it runs 0..39 in every vocabulary).
vocab_group_id = sha256 of the ordered 40-word vocabulary (first 16 hex chars).  ``controller.num_tries`` (3 on every
row) is logged but never used as a turn budget: MAX_TURNS = 40 (MTP paper).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from typing import Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from feedback import WORD_LENGTH, vocab_group_id  # noqa: E402

DATASET, SUBSET, SPLIT = "arianhosseini/mt_puzzles", "word_guess", "test"
SNAPSHOT_JSONL = os.path.join(BUNDLE, "data", "hf_snapshot", "word_guess", "test.jsonl")
SNAPSHOT_INSTRUCTION = os.path.join(BUNDLE, "data", "hf_snapshot", "word_guess", "instruction.txt")
MANIFEST_PATH = os.path.join(BUNDLE, "data", "word_guess", "official_test_manifest.json")
EXPECTED_ROWS = 400
EXPECTED_VOCABS = 10
VOCAB_SIZE = 40
MAX_TURNS = 40
SIMULATOR = "WordleRuleBasedUserSimulator"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_obj(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def audit(rows: List[dict]) -> dict:
    """Plan section 3 assertions; returns a summary dict (raises AssertionError on any violation)."""
    assert len(rows) == EXPECTED_ROWS, len(rows)
    groups: Dict[tuple, list] = defaultdict(list)
    for i, r in enumerate(rows):
        c = r["controller"]
        vocab, secret = c["wordle_vocab"], c["secret_word"]
        assert len(vocab) == VOCAB_SIZE and len(set(vocab)) == VOCAB_SIZE, i
        assert c["word_length"] == WORD_LENGTH and all(len(w) == WORD_LENGTH for w in vocab), i
        assert all(w.isalpha() and w.isupper() for w in vocab), i
        assert secret in vocab, i
        assert r["user_simulator_cfg_str"] == SIMULATOR, (i, r["user_simulator_cfg_str"])
        groups[tuple(vocab)].append(secret)
    assert len(groups) == EXPECTED_VOCABS, len(groups)
    assert len({frozenset(k) for k in groups}) == EXPECTED_VOCABS
    for vocab, secrets in groups.items():
        assert len(secrets) == VOCAB_SIZE and sorted(secrets) == sorted(vocab), "each word must be the secret exactly once"
    return {"rows": len(rows), "vocab_groups": len(groups), "rows_per_group": VOCAB_SIZE,
            "num_tries_distribution": dict(Counter(int(r["controller"]["num_tries"]) for r in rows)),
            "key_unique": len({r["key"] for r in rows}) == len(rows),
            "simulator": SIMULATOR}


def build_manifest(revision: str, force: bool = False) -> dict:
    if os.path.exists(MANIFEST_PATH) and not force:
        raise SystemExit(f"STOP: {MANIFEST_PATH} exists (frozen); --force only on explicit human request")
    with open(SNAPSHOT_JSONL) as f:
        raw = [json.loads(l) for l in f if l.strip()]
    summary = audit(raw)
    rows = []
    for i, r in enumerate(raw):
        c = r["controller"]
        rows.append({"episode_id": i, "key": r["key"], "vocab_group_id": vocab_group_id(c["wordle_vocab"]),
                     "wordle_vocab": list(c["wordle_vocab"]), "secret_word": c["secret_word"],
                     "num_tries": int(c["num_tries"]), "word_length": int(c["word_length"]),
                     "user_simulator_cfg_str": r["user_simulator_cfg_str"], "row_sha256": sha256_obj(r)})
    m = {"dataset": DATASET, "subset": SUBSET, "split": SPLIT, "dataset_revision": revision,
         "source_file": os.path.relpath(SNAPSHOT_JSONL, BUNDLE), "source_file_sha256": sha256_file(SNAPSHOT_JSONL),
         "instruction_file_sha256": sha256_file(SNAPSHOT_INSTRUCTION),
         "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
         "num_rows": len(rows), "max_turns": MAX_TURNS, "audit": summary,
         "vocab_groups": sorted({r["vocab_group_id"] for r in rows}), "rows": rows}
    m["manifest_sha256"] = sha256_obj(m["rows"])
    os.makedirs(os.path.dirname(MANIFEST_PATH), exist_ok=True)
    with open(MANIFEST_PATH, "w") as f:
        json.dump(m, f, indent=1)
    return m


def load_manifest(path: str = MANIFEST_PATH, verify: bool = True) -> dict:
    with open(path) as f:
        m = json.load(f)
    if verify:
        assert m["num_rows"] == len(m["rows"]) == EXPECTED_ROWS
        assert sha256_obj(m["rows"]) == m["manifest_sha256"], "manifest rows were modified"
        for r in m["rows"]:
            assert vocab_group_id(r["wordle_vocab"]) == r["vocab_group_id"]
    return m


def load_official_rows(limit=None) -> List[dict]:
    """Frozen official rows (with the secret; only the environment may read it).  Never regenerated."""
    m = load_manifest()
    rows = m["rows"] if limit is None else m["rows"][:limit]
    return rows


def public_view(row: dict) -> dict:
    """What a policy may see: the ordered vocabulary only (plan section 4)."""
    return {"vocab": tuple(row["wordle_vocab"]), "vocab_group_id": row["vocab_group_id"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--revision", default=None, help="Hugging Face dataset commit sha of the downloaded snapshot")
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    if args.build:
        assert args.revision, "--revision required"
        m = build_manifest(args.revision, args.force)
        print(f"manifest: {m['num_rows']} rows, {len(m['vocab_groups'])} vocab groups, revision {m['dataset_revision']}, "
              f"rows sha256 {m['manifest_sha256'][:16]}… -> {MANIFEST_PATH}")
    if args.audit or not args.build:
        m = load_manifest()
        raw = [{"key": r["key"], "controller": {"wordle_vocab": r["wordle_vocab"], "secret_word": r["secret_word"],
                                                 "num_tries": r["num_tries"], "word_length": r["word_length"]},
                "user_simulator_cfg_str": r["user_simulator_cfg_str"]} for r in m["rows"]]
        print("audit:", json.dumps(audit(raw)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
