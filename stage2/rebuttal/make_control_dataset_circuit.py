#!/usr/bin/env python
"""Token-matched UNINFORMATIVE-BELIEF control dataset for the circuit belief scratchpad (rebuttal, 2026-11-12).

Reviewer 3 (W3) / Reviewer 2: does the scratchpad gain come from the belief CONTENT or from the format / extra supervised
tokens?  Control: the Exact-Bayes+EIG v2 dataset with every <belief> body replaced by the maximum-entropy line
"0.50, 0.50, ..." (24 entries).  Queries, final guesses, prompts, turn structure, character counts and token counts are
unchanged (asserted per assistant message with the training tokenizer).  Writes

  data/circuit_decoding/sft/circuit_sft_v2_control_uninfbelief/exact_bayes_eig/{train,val}.jsonl + stats.json + control_summary.json
  data/circuit_decoding/frozen/circuit_sft_v2_control_uninfbelief_{manifest.json,sha256.txt}

The frozen v2 files are read only; nothing under circuit_sft_v2/ or frozen/circuit_sft_v2_* is modified.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import sys

BUNDLE = "/path/to/REPO_ROOT/stage2/circuit/hpc_bundle"
SRC = "data/circuit_decoding/sft/circuit_sft_v2/exact_bayes_eig"
DST = "data/circuit_decoding/sft/circuit_sft_v2_control_uninfbelief/exact_bayes_eig"
TOK_DIR = "outputs/stage2_circuit/exact_bayes_eig_v2_llama31_8b_lora_seed0/tokenizer"
V2_LIST = "data/circuit_decoding/frozen/circuit_sft_v2_sha256.txt"
V2_MANIFEST = "data/circuit_decoding/frozen/circuit_sft_v2_manifest.json"
NEW_LIST = "data/circuit_decoding/frozen/circuit_sft_v2_control_uninfbelief_sha256.txt"
NEW_MANIFEST = "data/circuit_decoding/frozen/circuit_sft_v2_control_uninfbelief_manifest.json"
BEL = re.compile(r"<belief>(.*?)</belief>", re.DOTALL)
CONST = ", ".join(["0.50"] * 24)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main():
    os.chdir(BUNDLE)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOK_DIR)
    os.makedirs(DST, exist_ok=True)
    summary = {"construction": "every <belief> body of the Exact-Bayes+EIG v2 dialogues replaced by 24 x '0.50' (maximum-entropy line); "
                               "queries, final guesses and all other fields unchanged", "constant_line": CONST, "source": SRC,
               "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "splits": {}}
    for split in ("train", "val"):
        n_rows = n_turns = n_bel = 0
        with open(f"{SRC}/{split}.jsonl") as fi, open(f"{DST}/{split}.jsonl", "w") as fo:
            for line in fi:
                r = json.loads(line)
                for m in r["messages"]:
                    if m["role"] != "assistant":
                        continue
                    n_turns += 1
                    orig = m["content"]
                    new, k = BEL.subn(lambda mm: "<belief>" + CONST + "</belief>", orig, count=1)
                    assert k == 1, "assistant turn without a belief line"
                    assert len(new) == len(orig), "character length changed"
                    a = tok(orig, add_special_tokens=False)["input_ids"]; b = tok(new, add_special_tokens=False)["input_ids"]
                    assert len(a) == len(b), f"token length changed {len(a)} -> {len(b)}"
                    assert a[: a.index(tok.convert_tokens_to_ids("belief")) + 2] == b[: b.index(tok.convert_tokens_to_ids("belief")) + 2]
                    m["content"] = new
                    n_bel += 1
                r["belief_source"] = "control_uninformative_constant_0.50 (rebuttal 2026-11-12; was teacher_posterior_marginals_replayed)"
                r["beliefs_verified"] = False
                r["guess_consistent_with_belief"] = False
                r["control"] = {"type": "uninformative_belief_token_matched", "constant_line": CONST, "derived_from": f"{SRC}/{split}.jsonl"}
                fo.write(json.dumps(r, separators=(",", ":")) + "\n")
                n_rows += 1
        summary["splits"][split] = {"rows": n_rows, "assistant_turns": n_turns, "belief_lines_replaced": n_bel,
                                    "char_and_token_lengths_identical_to_source": True}
        print(f"{split}: {n_rows} rows, {n_turns} assistant turns, {n_bel} belief lines replaced; char + token lengths identical")
    src_stats = json.load(open(f"{SRC}/stats.json"))
    json.dump({**src_stats, "control_note": "same dialogues as circuit_sft_v2/exact_bayes_eig with uninformative belief lines; "
               "token statistics identical by construction (see control_summary.json)"}, open(f"{DST}/stats.json", "w"), indent=1)
    json.dump(summary, open(f"{DST}/control_summary.json", "w"), indent=1)
    # frozen list: the v2 code / prompt entries + the control data files
    lines = []
    for line in open(V2_LIST):
        d, rel = line.split()
        if rel.startswith("data/circuit_decoding/sft/circuit_sft_v2/"):
            continue                                   # the v2 datasets are not inputs of the control run
        lines.append((sha256_file(rel), rel))
        assert lines[-1][0] == d, f"frozen v2 file changed on disk: {rel}"
    for fn in ("train.jsonl", "val.jsonl", "stats.json", "control_summary.json"):
        rel = f"{DST}/{fn}"; lines.append((sha256_file(rel), rel))
    lines.append((sha256_file(V2_LIST), V2_LIST)); lines.append((sha256_file(V2_MANIFEST), V2_MANIFEST))
    with open(NEW_LIST, "w") as f:
        for d, rel in lines:
            f.write(f"{d}  {rel}\n")
    man = json.load(open(V2_MANIFEST))
    man.update(version="circuit_sft_v2_control_uninfbelief", created_utc=summary["created_utc"],
               derived_from={"manifest": V2_MANIFEST, "manifest_sha256": sha256_file(V2_MANIFEST), "sha256_list": V2_LIST},
               control=summary, sft={"exact_bayes_eig": {fn: sha256_file(f"{DST}/{fn}") for fn in ("train.jsonl", "val.jsonl", "stats.json")}},
               sha256_list=NEW_LIST)
    json.dump(man, open(NEW_MANIFEST, "w"), indent=1)
    print(f"wrote {NEW_LIST} ({len(lines)} entries) and {NEW_MANIFEST}; prompt_template_sha256={man['prompt_template_sha256'][:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
