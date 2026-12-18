"""Generate a frozen synthetic Episode Bank (plan sections 6-9): debug / pilot / main presets.

    MTP_OFFLINE=1 python generate_episode_bank.py --preset main --out-dir data/movie_recommendation/episode_bank_main

Writes train/val/synthetic_test.jsonl (split by movie set), title_vocabulary.json, bank_manifest.json, then runs
the bank validation (validate_episode.py) and the official-comparison report (report_episode_bank.py).
Exit 1 if validation fails or the report is not accepted.  Refuses to overwrite an existing bank.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from movie_generator import GENERATOR_VERSION, generate_bank  # noqa: E402
from movie_task import (EPISODE_SCHEMA_VERSION, exclusions_summary, load_official_manifest,  # noqa: E402
                        official_exclusions, sha256_file)

PRESETS = {
    "debug": {"n_sets": 4, "users_per_set": 5, "split_sets": [2, 1, 1], "vocab_size": 240},
    "pilot": {"n_sets": 20, "users_per_set": 20, "split_sets": [16, 2, 2], "vocab_size": 600},
    "main": {"n_sets": 220, "users_per_set": 20, "split_sets": [180, 20, 20], "vocab_size": 600},
}
DEFAULT_SEED = 20260912


def write_jsonl(path: str, rows) -> int:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    return len(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS), required=True)
    ap.add_argument("--bank-name", default=None, dest="bank_name")
    ap.add_argument("--out-dir", required=True, dest="out_dir")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--official", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    if os.path.exists(os.path.join(args.out_dir, "bank_manifest.json")) and not args.force:
        print(f"refusing to overwrite existing bank {args.out_dir} (use --force)")
        return 3
    preset = PRESETS[args.preset]
    bank_name = args.bank_name or args.preset
    man = load_official_manifest(args.official)
    exc = official_exclusions(man)
    bank = generate_bank(bank_name, preset["n_sets"], preset["users_per_set"], preset["split_sets"], args.seed,
                         preset["vocab_size"], exc)
    os.makedirs(args.out_dir, exist_ok=True)
    splits_info = {}
    for split, eps in bank["splits"].items():
        p = os.path.join(args.out_dir, f"{split}.jsonl")
        n = write_jsonl(p, eps)
        splits_info[split] = {"rows": n, "sets": len({e["set_id"] for e in eps}), "sha256": sha256_file(p),
                              "set_ids": sorted({e["set_id"] for e in eps})}
    with open(os.path.join(args.out_dir, "title_vocabulary.json"), "w") as f:
        json.dump(bank["vocabulary"], f, indent=0)
    all_eps = [e for eps in bank["splits"].values() for e in eps]
    manifest = {
        "schema_version": EPISODE_SCHEMA_VERSION,
        "config": {**bank["config"], "preset": args.preset,
                   "official_test_manifest_hash": man["_file_sha256"],
                   "official_manifest_sha256": man["manifest_sha256"],
                   "official_exclusions": exclusions_summary(exc)},
        "num_episodes": len(all_eps),
        "num_unique_theta": len({e["theta_key"] for e in all_eps}),
        "num_distinct_tables": len({e["table_hash"] for e in all_eps}),
        "splits": splits_info,
        "title_vocabulary_sha256": sha256_file(os.path.join(args.out_dir, "title_vocabulary.json")),
    }
    with open(os.path.join(args.out_dir, "bank_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"bank {bank_name}: {manifest['num_episodes']} episodes, {manifest['num_unique_theta']} unique theta, "
          f"{manifest['num_distinct_tables']} tables; rejected {bank['config']['rejected']} -> {args.out_dir}")
    from validate_episode import main as validate_main
    from report_episode_bank import main as report_main
    rc = validate_main(["--bank", args.out_dir] + (["--official", args.official] if args.official else []))
    if rc != 0:
        return rc
    return report_main(["--bank", args.out_dir] + (["--official", args.official] if args.official else []))


if __name__ == "__main__":
    sys.exit(main())
