"""Frozen 1,800-dialogue Stage-3 subsets of the Stage-2 ELBO+EIG SFT train sets (stage3 plan rev 2, decisions D6-D7).

    python stage3/data/make_subsets.py [--seed 0] [--n 1800] [--task circuit movie word]

Selection (deterministic, stratified, never resampled):
* circuit  (3,397 rows, 2,104 distinct truth tables): 1,800 episodes with pairwise-distinct truth tables where possible,
           allocated across the inventories in the train split's proportions (3/3/0 : 3/3/1 : 1/5/2 = 242 : 1,585 : 1,570 ->
           128 : 840 : 832); an inventory with fewer distinct tables than its allocation (3/3/0 has 122) fills the rest with
           second episodes of distinct tables, recorded in the manifest.
* movie    (180 train score tables x 20 users): 10 users of every table (per-table seeded permutation).
* word     (90 train vocabularies x 40 secrets): 20 secrets of every vocabulary (per-vocabulary seeded permutation).

Rows are copied verbatim (byte-identical JSON objects re-serialised) from the frozen SFT files, whose sha256 must equal the
entry of the bundle's frozen list.  Outputs: stage3/data/subsets/<task>_<n>_seed<seed>.jsonl, stage3/data/manifests/<task>_<n>_seed<seed>.json
(source hash, subset hash, selection rule, group counts, row ids) and stage3/docs/stage3_subsets_report.md."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
import time

import numpy as np

STAGE2 = "/path/to/REPO_ROOT/stage2"
STAGE3 = "/path/to/REPO_ROOT/stage3"
SOURCES = {
    "circuit": {"train": f"{STAGE2}/circuit/hpc_bundle/data/circuit_decoding/sft/circuit_sft_v1/elbo_eig/train.jsonl",
                "val": f"{STAGE2}/circuit/hpc_bundle/data/circuit_decoding/sft/circuit_sft_v1/elbo_eig/val.jsonl",
                "frozen_list": f"{STAGE2}/circuit/hpc_bundle/data/circuit_decoding/frozen/circuit_pre_job_d_v1_sha256.txt",
                "frozen_rel": "data/circuit_decoding/sft/circuit_sft_v1/elbo_eig/train.jsonl",
                "bank_train": f"{STAGE2}/circuit/hpc_bundle/data/circuit_decoding/episode_bank_main/train.jsonl",
                "schema": "circuit_sft_v1", "n_train": 3397, "n_val": 435},
    "movie": {"train": f"{STAGE2}/movie/hpc_bundle_movie/data/movie_recommendation/sft/movie_sft_v2/elbo_eig/train.jsonl",
              "val": f"{STAGE2}/movie/hpc_bundle_movie/data/movie_recommendation/sft/movie_sft_v2/elbo_eig/val.jsonl",
              "frozen_list": f"{STAGE2}/movie/hpc_bundle_movie/data/movie_recommendation/frozen/movie_v2_sft_sha256.txt",
              "frozen_rel": "data/movie_recommendation/sft/movie_sft_v2/elbo_eig/train.jsonl",
              "schema": "movie_sft_v2", "n_train": 3600, "n_val": 400},
    "word": {"train": f"{STAGE2}/word/hpc_bundle_word/data/word_guess_stage2/sft/word_sft_v2/elbo_eig/train.jsonl",
             "val": f"{STAGE2}/word/hpc_bundle_word/data/word_guess_stage2/sft/word_sft_v2/elbo_eig/val.jsonl",
             "frozen_list": f"{STAGE2}/word/hpc_bundle_word/data/word_guess_stage2/frozen/word_sft_v2_sha256.txt",
             "frozen_rel": "data/word_guess_stage2/sft/word_sft_v2/elbo_eig/train.jsonl",
             "schema": "word_sft_v2", "n_train": 3600, "n_val": 400},
}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def frozen_entry(list_path, rel):
    for line in open(list_path):
        parts = line.strip().split("  ", 1)
        if len(parts) == 2 and parts[1] == rel:
            return parts[0]
    raise RuntimeError(f"{rel} not in {list_path}")


def read_rows(path, schema):
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                assert r["schema_version"] == schema, r["schema_version"]
                rows.append(r)
    return rows


def select_circuit(rows, n, seed, src):
    bank = {}
    with open(src["bank_train"]) as f:
        for line in f:
            b = json.loads(line)
            comp = b["components"]
            bank[b["episode_id"]] = (b["theta_star"], f"{comp['AND']}/{comp['OR']}/{comp['NOT']}")
    for r in rows:
        r["_theta"], r["_inv"] = bank[r["episode_id"]]
    by_inv = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by_inv[r["_inv"]].append(i)
    invs = sorted(by_inv)
    counts = {k: len(v) for k, v in by_inv.items()}
    # proportional allocation (largest remainder)
    raw = {k: n * counts[k] / len(rows) for k in invs}
    alloc = {k: int(np.floor(raw[k])) for k in invs}
    for k in sorted(invs, key=lambda k: raw[k] - alloc[k], reverse=True)[: n - sum(alloc.values())]:
        alloc[k] += 1
    rng = np.random.RandomState(seed)
    chosen, notes = [], {}
    for k in invs:
        groups = collections.defaultdict(list)
        for i in by_inv[k]:
            groups[rows[i]["_theta"]].append(i)
        keys = sorted(groups)
        rng.shuffle(keys)
        first = [min(groups[t]) for t in keys]                     # one episode (lowest row) per distinct table
        pick = first[: alloc[k]]
        dup = 0
        if len(pick) < alloc[k]:                                    # fewer distinct tables than the allocation
            extra = [i for t in keys for i in sorted(groups[t])[1:]]
            rng.shuffle(extra)
            dup = alloc[k] - len(pick)
            pick += extra[:dup]
        assert len(pick) == alloc[k], (k, len(pick), alloc[k])
        chosen += pick
        notes[k] = {"train_rows": counts[k], "distinct_tables": len(keys), "allocated": alloc[k], "distinct_tables_used": min(alloc[k], len(keys)),
                    "second_episodes_of_a_used_table": dup}
    chosen = sorted(chosen)
    thetas = [rows[i]["_theta"] for i in chosen]
    notes["_summary"] = {"selected": len(chosen), "distinct_tables_in_subset": len(set(thetas)), "duplicate_table_rows": len(thetas) - len(set(thetas))}
    return chosen, "distinct truth tables first, proportional per inventory (largest remainder), seeded group shuffle", notes


def select_grouped(rows, n, seed, key_fn, per_group):
    groups = collections.defaultdict(list)
    for i, r in enumerate(rows):
        groups[key_fn(r)].append(i)
    keys = sorted(groups)
    assert n == per_group * len(keys), (n, per_group, len(keys))
    chosen = []
    for gi, k in enumerate(keys):
        idx = sorted(groups[k])
        perm = np.random.RandomState(seed * 100003 + gi).permutation(len(idx))
        chosen += sorted(idx[j] for j in perm[:per_group])
    notes = {"groups": len(keys), "rows_per_group": {k: len(v) for k, v in list(groups.items())[:3]} | {"...": "all equal"}, "selected_per_group": per_group,
             "_summary": {"selected": len(chosen), "groups_covered": len(keys)}}
    return sorted(chosen), f"{per_group} rows of every group (per-group seeded permutation)", notes


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=1800)
    ap.add_argument("--task", nargs="*", default=["circuit", "movie", "word"])
    args = ap.parse_args(argv)
    L = ["# Stage-3 frozen subsets", "", f"Generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')} on {os.uname().nodename}; seed {args.seed}; n {args.n} per task", ""]
    for task in args.task:
        src = SOURCES[task]
        sha = sha256_file(src["train"])
        want = frozen_entry(src["frozen_list"], src["frozen_rel"])
        if sha != want:
            raise RuntimeError(f"{task}: train file sha256 {sha} != frozen list entry {want}")
        rows = read_rows(src["train"], src["schema"])
        assert len(rows) == src["n_train"], len(rows)
        if task == "circuit":
            chosen, rule, notes = select_circuit(rows, args.n, args.seed, src)
            group_of = lambda r: r["_inv"]  # noqa: E731
        elif task == "movie":
            chosen, rule, notes = select_grouped(rows, args.n, args.seed, lambda r: r["episode_id"].split("_")[1], 10)
            group_of = lambda r: r["episode_id"].split("_")[1]  # noqa: E731
        else:
            chosen, rule, notes = select_grouped(rows, args.n, args.seed, lambda r: r["vocab_group_id"], 20)
            group_of = lambda r: r["vocab_group_id"]  # noqa: E731
        assert len(chosen) == args.n and len(set(chosen)) == args.n
        out = os.path.join(STAGE3, "data", "subsets", f"{task}_{args.n}_seed{args.seed}.jsonl")
        with open(out, "w") as f:
            for i in chosen:
                r = {k: v for k, v in rows[i].items() if not k.startswith("_")}
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
        group_counts = collections.Counter(group_of(rows[i]) for i in chosen)
        man = {"task": task, "n": args.n, "seed": args.seed, "selection_rule": rule, "source_train_file": src["train"], "source_train_sha256": sha,
               "source_frozen_list": src["frozen_list"], "source_val_file": src["val"], "source_val_sha256": sha256_file(src["val"]),
               "schema_version": src["schema"], "subset_file": out, "subset_sha256": sha256_file(out),
               "row_ids": [rows[i]["episode_id"] for i in chosen], "source_row_indices": chosen,
               "group_counts": dict(sorted(group_counts.items())) if task == "circuit" else {"n_groups": len(group_counts), "per_group": sorted(set(group_counts.values()))},
               "notes": notes, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        mp = os.path.join(STAGE3, "data", "manifests", f"{task}_{args.n}_seed{args.seed}.json")
        with open(mp, "w") as f:
            json.dump(man, f, indent=1)
        L += [f"## {task}", "", f"- source `{src['train']}` (sha256 {sha[:16]}…, {len(rows)} rows, frozen-list entry verified)",
              f"- rule: {rule}", f"- subset `{out}` (sha256 {man['subset_sha256'][:16]}…, {len(chosen)} rows)",
              f"- groups: {json.dumps(man['group_counts'])}", f"- notes: {json.dumps(notes['_summary'])}"]
        if task == "circuit":
            for k, v in notes.items():
                if not k.startswith("_"):
                    L.append(f"  - inventory {k}: {json.dumps(v)}")
        L.append("")
        print(f"{task}: {len(chosen)} rows -> {out}; {json.dumps(notes['_summary'])}", flush=True)
    rp = os.path.join(STAGE3, "docs", "stage3_subsets_report.md")
    with open(rp, "w") as f:
        f.write("\n".join(L))
    print(rp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
