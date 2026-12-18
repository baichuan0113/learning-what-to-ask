"""Track C data (stage3 plan rev 2, Appendix A; rev 1, section 7): recompile the frozen Stage-2 dialogues of the three
1,800-row subsets (+ the frozen validation files) into the canonical envelope.  Deterministic, no teacher is re-run:

* every assistant message is mapped by c_protocol.canonicalize_assistant (payloads verbatim) and the inverse mapping must
  give back the original message byte-for-byte (100 % round-trip, asserted per message);
* the dialogue's prompt messages are replaced by the Track C prompts (stage3/prompts_c/, built by make_prompts_c.py):
  circuit / movie system message + last-turn user message, word first user message (vocabulary rendered as before);
  the frozen text must equal the frozen prompt exactly before it is replaced;
* environment messages are untouched; schema_version gets the suffix '_c'; prompt_template_sha256 becomes the canonical
  template hash (computed with each bundle's own hash formula).

    python stage3/canonical/canonicalize.py   -> stage3/data/canonical/<task>_1800_seed0_c.jsonl, <task>_val_c.jsonl,
                                                 stage3/data/manifests/<task>_1800_seed0_c.json, stage3/docs/canonical_qc.md"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
STAGE3 = os.path.abspath(os.path.join(HERE, ".."))
STAGE2 = os.path.join(os.path.dirname(STAGE3), "stage2")
sys.path.insert(0, os.path.join(STAGE3, "evaluation", "c_protocol"))
from c_protocol import C_VERSION, WRAPPER, canonicalize_assistant, decanonicalize_assistant  # noqa: E402

PROMPTS_C = os.path.join(STAGE3, "prompts_c")
BUNDLES = {"circuit": f"{STAGE2}/circuit/hpc_bundle", "movie": f"{STAGE2}/movie/hpc_bundle_movie", "word": f"{STAGE2}/word/hpc_bundle_word"}
TRACK_N = {t: os.path.join(STAGE3, "data", "manifests", f"{t}_1800_seed0.json") for t in BUNDLES}
SCHEMAS = {"circuit": "circuit_sft_v1", "movie": "movie_sft_v2", "word": "word_sft_v2"}
PROMPT_DIRS = {"circuit": ("circuit", f"{STAGE2}/circuit/hpc_bundle/prompts"), "movie": ("movie_v2", f"{STAGE2}/movie/hpc_bundle_movie/prompts_v2"),
               "word": ("word", f"{STAGE2}/word/hpc_bundle_word/prompts")}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load(name, path, extra_path):
    if extra_path not in sys.path:
        sys.path.insert(0, extra_path)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def prompt_pair(task):
    """(frozen prompts dict, canonical prompts dict) with the bundle's own template hash formula."""
    key, frozen_dir = PROMPT_DIRS[task]
    cdir = os.path.join(PROMPTS_C, key)
    if task == "circuit":
        sf = _load("circuit_sft_format_canon", os.path.join(BUNDLES[task], "sft_format.py"), BUNDLES[task])
        f = sf.load_prompts(os.path.join(frozen_dir, "circuit_decoding_instruction.txt"), os.path.join(frozen_dir, "circuit_decoding_last_turn_prompt.txt"))
        c = sf.load_prompts(os.path.join(cdir, "circuit_decoding_instruction.txt"), os.path.join(cdir, "circuit_decoding_last_turn_prompt.txt"))
        return f, c
    if task == "movie":
        sf = _load("movie_sft_format_canon", os.path.join(BUNDLES[task], "sft_format.py"), BUNDLES[task])
        f = sf.load_prompts(os.path.join(frozen_dir, "movie_recommendation_instruction.txt"), os.path.join(frozen_dir, "movie_recommendation_last_turn_prompt.txt"))
        c = sf.load_prompts(os.path.join(cdir, "movie_recommendation_instruction.txt"), os.path.join(cdir, "movie_recommendation_last_turn_prompt.txt"))
        return f, c
    cm = _load("word_common_canon", os.path.join(BUNDLES[task], "stage2_word_guess", "common.py"), BUNDLES[task])
    f = cm.prompt_info(os.path.join(frozen_dir, "word_guess_instruction.txt"))
    c = cm.prompt_info(os.path.join(cdir, "word_guess_instruction.txt"))
    return f, c


def canonicalize_row(task, r, fp, cp):
    """One dialogue -> its canonical copy + the number of assistant messages mapped; raises on any mismatch."""
    msgs = [dict(m) for m in r["messages"]]
    n_assist = 0
    if task in ("circuit", "movie"):
        assert msgs[0]["role"] == "system" and msgs[0]["content"] == fp["instruction"], (task, r["episode_id"], "system prompt != frozen")
        msgs[0]["content"] = cp["instruction"]
        last_users = [i for i, m in enumerate(msgs) if m["role"] == "user" and m["content"] == fp["last_turn"]]
        assert len(last_users) == 1 and last_users[0] == len(msgs) - 2, (task, r["episode_id"], "last-turn prompt not found exactly once before the final turn")
        msgs[last_users[0]]["content"] = cp["last_turn"]
    else:
        pre, post = fp["text"].split("[VOCAB]")
        cpre, cpost = cp["text"].split("[VOCAB]")
        m0 = msgs[0]["content"]
        assert msgs[0]["role"] == "user" and m0.startswith(pre) and m0.endswith(post) and len(m0) > len(pre) + len(post), (task, r["episode_id"], "first user message != frozen instruction")
        vocab_str = m0[len(pre):len(m0) - len(post)]
        assert vocab_str.startswith("[") and vocab_str.endswith("]") and vocab_str.count(",") == 39, vocab_str[:60]
        msgs[0]["content"] = cpre + vocab_str + cpost
    for i, m in enumerate(msgs):
        if m["role"] == "assistant":
            c = canonicalize_assistant(task, m["content"])
            assert decanonicalize_assistant(task, c) == m["content"], (task, r["episode_id"], i, "round trip failed")
            m["content"] = c
            n_assist += 1
    out = dict(r)
    out["messages"] = msgs
    assert out["schema_version"] == SCHEMAS[task] and out["prompt_template_sha256"] == fp["template_sha256"], (task, r.get("episode_id"))
    out["schema_version"] = SCHEMAS[task] + "_c"
    out["prompt_template_sha256"] = cp["template_sha256"]
    out["canonical"] = {"track": "C", "protocol": C_VERSION, "source_schema_version": SCHEMAS[task], "source_prompt_template_sha256": fp["template_sha256"],
                        "wrapper_sha256": hashlib.sha256(WRAPPER.encode()).hexdigest(), "compiler": "stage3/canonical/canonicalize.py"}
    return out, n_assist


def convert_file(task, src, dst, fp, cp):
    n_rows = n_assist = 0
    with open(src) as fi, open(dst + ".tmp", "w") as fo:
        for line in fi:
            if not line.strip():
                continue
            r = json.loads(line)
            out, k = canonicalize_row(task, r, fp, cp)
            fo.write(json.dumps(out, separators=(",", ":")) + "\n")
            n_rows += 1
            n_assist += k
    os.replace(dst + ".tmp", dst)
    return n_rows, n_assist


def main(argv=None):
    out_dir = os.path.join(STAGE3, "data", "canonical")
    os.makedirs(out_dir, exist_ok=True)
    pman = json.load(open(os.path.join(PROMPTS_C, "prompts_c_manifest.json")))
    L = ["# Track C canonical data: build + round-trip QC", "", f"Generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')} by `stage3/canonical/canonicalize.py` "
         f"(wrapper sha256 {pman['wrapper_sha256'][:16]}…).", "", "| Task | source (Track N subset / frozen val) | rows | assistant turns mapped | round trip | "
         "canonical file | prompt template sha256 (frozen -> canonical) |", "|---|---|---:|---:|---|---|---|"]
    for task in ("circuit", "movie", "word"):
        base = json.load(open(TRACK_N[task]))
        assert base["task"] == task and sha256_file(base["subset_file"]) == base["subset_sha256"], f"{task}: Track N subset no longer matches its manifest"
        assert sha256_file(base["source_val_file"]) == base["source_val_sha256"], f"{task}: frozen val file changed"
        fp, cp = prompt_pair(task)
        train_out = os.path.join(out_dir, f"{task}_1800_seed0_c.jsonl")
        val_out = os.path.join(out_dir, f"{task}_val_c.jsonl")
        n_tr, a_tr = convert_file(task, base["subset_file"], train_out, fp, cp)
        n_va, a_va = convert_file(task, base["source_val_file"], val_out, fp, cp)
        assert n_tr == base["n"] == 1800, n_tr
        key = PROMPT_DIRS[task][0]
        man = {"task": task, "canonical": True, "track": "C", "protocol": C_VERSION, "schema_version": SCHEMAS[task] + "_c",
               "canonical_of": TRACK_N[task], "canonical_of_sha256": sha256_file(TRACK_N[task]),
               "source_subset_file": base["subset_file"], "source_subset_sha256": base["subset_sha256"],
               "source_train_file": base["source_train_file"], "source_train_sha256": base["source_train_sha256"], "source_frozen_list": base["source_frozen_list"],
               "source_val_file": base["source_val_file"], "source_val_sha256": base["source_val_sha256"],
               "subset_file": train_out, "subset_sha256": sha256_file(train_out), "n": n_tr, "n_assistant_turns": a_tr,
               "val_file": val_out, "val_sha256": sha256_file(val_out), "n_val": n_va, "n_val_assistant_turns": a_va,
               "prompt_template_sha256": cp["template_sha256"], "source_prompt_template_sha256": fp["template_sha256"],
               "prompt_files": {k: v for k, v in pman["files"].items() if k.startswith(key + "/")}, "wrapper_sha256": pman["wrapper_sha256"],
               "round_trip": "PASS: every assistant message decanonicalises byte-identically; every prompt message equalled the frozen prompt before replacement",
               "selection_rule": base["selection_rule"], "row_ids": base.get("row_ids"), "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        mp = os.path.join(STAGE3, "data", "manifests", f"{task}_1800_seed0_c.json")
        with open(mp, "w") as f:
            json.dump(man, f, indent=1)
        L.append(f"| {task} | {os.path.basename(base['subset_file'])} ({base['subset_sha256'][:12]}…) / {os.path.basename(base['source_val_file'])} | {n_tr} + {n_va} val | "
                 f"{a_tr:,} + {a_va:,} val | PASS | {os.path.basename(train_out)} ({man['subset_sha256'][:12]}…) | {fp['template_sha256'][:12]}… -> {cp['template_sha256'][:12]}… |")
        print(f"{task}: {n_tr} train rows ({a_tr:,} assistant turns), {n_va} val rows ({a_va:,}); round trip PASS -> {train_out}", flush=True)
    L += ["", "Prompt edits (from `stage3/prompts_c/prompts_c_manifest.json`):", ""]
    for k, v in pman["files"].items():
        L.append(f"- `{k}`: {len(v['edits'])} edit(s){' + wrapper' if v['wrapper_prepended'] else ''}; sha256 {v['source_sha256'][:12]}… -> {v['output_sha256'][:12]}…")
        for e in v["edits"]:
            L.append(f"  - `{e['old'][:110]}` -> `{e['new'][:110]}`")
    L += ["", "```text", "CANONICAL DATA QC PASS", "```", ""]
    with open(os.path.join(STAGE3, "docs", "canonical_qc.md"), "w") as f:
        f.write("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
