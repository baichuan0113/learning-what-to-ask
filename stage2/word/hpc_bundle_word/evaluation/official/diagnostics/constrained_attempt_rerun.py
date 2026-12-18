#!/usr/bin/env python
"""DIAGNOSTIC (rebuttal, 2026-11-11): re-run a Word Guess student with a vocabulary-constrained repair of invalid attempts.

Motivation: the Llama-3.1-8B seed-1 belief-scratchpad student's greedy first guess on one test vocabulary is "WARD", which is
not a vocabulary word; from that state (never seen in training) it never recovers (37/39 episodes fail).  The frozen protocol
counts an invalid attempt as a consumed turn and keeps the raw output in the transcript.  This script keeps EVERYTHING of the
frozen evaluator (prompts, greedy decoding, budgets, environment, metrics) and changes ONE thing: when a turn's output has no
valid <attempt>, the attempt is re-decoded greedily under a token trie of the episode's 40 vocabulary words.

  * valid turn                       -> unchanged (bit-identical to the official run on the same GPU type)
  * <attempt>W</attempt>, W not in V -> text up to the last "<attempt>" is kept; W</attempt> re-decoded under the trie
  * no <attempt> tag                 -> text cut after the last complete <feedback>/<check>/<candidates> block, "\\n<attempt>" appended,
                                        the word decoded under the trie
The repaired text is what the environment scores and what the student sees in its own history on later turns.  Every repair is
logged per turn (reason, original attempt, repaired attempt).  Output goes to a SEPARATE directory
(outputs/stage2_word/diag_constrained_attempt/<config>/<condition>/), never into an official evaluation directory, and the
finalize step pairs every row with the official unconstrained record of the same row.

    python evaluation/official/diagnostics/constrained_attempt_rerun.py --config <yaml> --condition <c> [--limit N] --mode full --shard k/n
    python evaluation/official/diagnostics/constrained_attempt_rerun.py --config <yaml> --condition <c> [--limit N] --mode finalize --official-dir <dir>
    python evaluation/official/diagnostics/constrained_attempt_rerun.py --selftest   (tokenizer-only check of the trie construction)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
OFFICIAL = os.path.abspath(os.path.join(HERE, ".."))
BUNDLE = os.path.abspath(os.path.join(OFFICIAL, "..", ".."))
for p in (OFFICIAL, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

from evaluate_official_word import (budget_of, episode_path, finalize_metrics, load_completed, load_config, log, run_episode,  # noqa: E402
                                    training_tokenizer_fingerprint, write_json_atomic)
from interactive_environment import load_episodes, prompt_info_frozen, resolve  # noqa: E402
from model_loader import (adapter_path, conditions_of, display_of, generate_greedy, has_adapter, is_base, load_model,  # noqa: E402
                          load_tokenizer, protocol_of, same_tokenizer, stop_token_ids, tokenizer_fingerprint)
from stage2_word_guess.common import MAX_TURNS  # noqa: E402
from stage2_word_guess.sft_format import parse_attempt  # noqa: E402

CLOSERS = ("</candidates>", "</check>", "</feedback>")
OUT_ROOT_DEFAULT = "outputs/stage2_word/diag_constrained_attempt"


def common_prefix_len(seqs: List[List[int]]) -> int:
    n = min(len(s) for s in seqs)
    for i in range(n):
        if len({s[i] for s in seqs}) > 1:
            return i
    return n


def build_trie(tok, chat_prefix_text: str, vocab: List[str]) -> Tuple[List[int], Dict[str, Tuple[int, ...]], dict]:
    """Tokenize chat_prefix_text + W + '</attempt>' for every W; split at the longest common token prefix (the last tokens of
    '<attempt>' can merge with the first letter of W, e.g. '>M'), and return (common prefix ids, tails per word, token trie)."""
    # two tokenizations per word: the natural one (where the '>' of <attempt> may merge with the first letter, e.g. '>M') and the
    # split one ('>' followed by the stand-alone tokens of 'W</attempt>'), so that every word stays reachable whichever way the
    # model tokenizes the tag boundary; both spell the same string.
    base_ids = tok(chat_prefix_text, add_special_tokens=False)["input_ids"]
    variants: Dict[str, List[List[int]]] = {}
    for w in vocab:
        v1 = tok(chat_prefix_text + w + "</attempt>", add_special_tokens=False)["input_ids"]
        v2 = base_ids + tok(w + "</attempt>", add_special_tokens=False)["input_ids"]
        variants[w] = [v1] if v1 == v2 else [v1, v2]
    seqs = [v for vs in variants.values() for v in vs]
    L = common_prefix_len(seqs)
    start = seqs[0][:L]
    tails = {w: tuple(vs[0][L:]) for w, vs in variants.items()}          # natural tails (reported)
    trie: dict = {}
    for w, vs in variants.items():
        for v in vs:
            node = trie
            for tid in v[L:]:
                node = node.setdefault(tid, {})
            assert node.get("$", w) == w, "two words share a token path"
            node["$"] = w
    return start, tails, trie


class AttemptRepairer:
    def __init__(self, model, tok, stop_ids: List[int]):
        self.model, self.tok, self.eot = model, tok, int(stop_ids[0])

    def split_for_repair(self, raw: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """-> (reason, prefix_text, original_attempt); reason None = nothing to repair (decided by the caller with the vocabulary)."""
        try:
            guess = parse_attempt(raw)
        except ValueError:
            guess = None
        if guess is not None:
            k = raw.rfind("<attempt>")
            return "attempt_not_in_vocabulary", raw[: k + len("<attempt>")], guess
        cut = 0
        for c in CLOSERS:
            j = raw.rfind(c)
            if j >= 0:
                cut = max(cut, j + len(c))
        prefix = (raw[:cut].rstrip() + "\n" if cut else "") + "<attempt>"
        return "no_attempt_tag", prefix, None

    def constrained_word(self, messages: List[dict], prefix_text: str, vocab: List[str]) -> Tuple[str, dict]:
        import torch
        chat = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        start, tails, trie = build_trie(self.tok, chat + prefix_text, vocab)
        L = len(start)
        eot = self.eot

        def allowed(batch_id, input_ids):
            node = trie
            for tid in input_ids[L:].tolist():
                node = node.get(int(tid))
                if node is None:
                    return [eot]
            kids = [k for k in node if k != "$"]
            return kids if kids else [eot]

        with torch.no_grad():
            inp = torch.tensor([start], device=self.model.device)
            out = self.model.generate(input_ids=inp, attention_mask=torch.ones_like(inp), max_new_tokens=max(len(t) for t in tails.values()) + 1,
                                      do_sample=False, num_beams=1, temperature=None, top_p=None, top_k=None,
                                      prefix_allowed_tokens_fn=allowed, eos_token_id=[eot], pad_token_id=self.tok.pad_token_id)
        gen = tuple(int(x) for x in out[0, L:].tolist())
        if gen and gen[-1] == eot:
            gen = gen[:-1]
        node = trie
        for tid in gen:                                   # follow the decoded path to its leaf word (either tokenization)
            node = node.get(tid, {})
        if "$" in node:
            return node["$"], {"decoded_tail": list(gen), "exact_trie_match": True}
        best = max(tails, key=lambda w: sum(1 for a, b in zip(tails[w], gen) if a == b))      # should not happen; logged if it does
        return best, {"decoded_tail": list(gen), "exact_trie_match": False}

    def repair(self, messages: List[dict], raw: str, vocab: List[str]) -> Tuple[str, Optional[dict]]:
        try:
            guess = parse_attempt(raw)
        except ValueError:
            guess = None
        if guess is not None and guess in vocab:
            return raw, None
        reason, prefix, original = self.split_for_repair(raw)
        word, dbg = self.constrained_word(messages, prefix, vocab)
        return prefix + word + "</attempt>", {"reason": reason, "original_attempt": original, "repaired_attempt": word, **dbg,
                                              "original_output_tail": raw[-160:]}


def selftest() -> int:
    """Tokenizer-only check: build the trie for the seed-1 row-40 first-turn prefix and show the tails (login-node safe)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.join(BUNDLE, "outputs/stage2_word/elbo_eig_v2_llama31_8b_lora_seed1/tokenizer"))
    ep = json.load(open(os.path.join(BUNDLE, "outputs/stage2_word/eval_rebuttal_official100_llama31_8b_seed1/elbo_eig_student_v2_seed1/episodes/row_0040.json")))
    raw = ep["turns"][0]["raw_model_output"]
    vocab = [w.replace(" ", "").strip() for w in raw.split("<candidates>")[1].split("</candidates>")[0].split(",")]
    rep = AttemptRepairer.__new__(AttemptRepairer); rep.tok = tok
    reason, prefix, original = rep.split_for_repair(raw)
    print("reason:", reason, "| original attempt:", original, "| prefix tail:", repr(prefix[-40:]))
    start, tails, trie = build_trie(tok, "<|start_header_id|>assistant<|end_header_id|>\n\n" + prefix, vocab)
    print("common prefix ends with:", tok.convert_ids_to_tokens(start[-3:]), "| tail lengths:", sorted({len(t) for t in tails.values()}))
    print("tails:", {w: tok.convert_ids_to_tokens(list(t)) for w, t in list(tails.items())[:6]})
    assert len({t for t in tails.values()}) == len(vocab), "tails not distinct"
    root_kids = [tok.convert_ids_to_tokens(k) for k in trie if k != "$"]
    print("root children:", root_kids)
    assert ">" in root_kids, "split variant missing at the root"
    # every word reachable through the plain '>' branch
    reach = set()
    def walk(node):
        if "$" in node: reach.add(node["$"])
        for k, v in node.items():
            if k != "$": walk(v)
    walk(trie[tok.convert_tokens_to_ids(">")]); assert reach == set(vocab), f"unreachable via '>': {set(vocab) - reach}"
    # a tail must never be a strict prefix of another tail (the trie would end early)
    for a in tails.values():
        for b in tails.values():
            assert a == b or b[:len(a)] != a, "prefix-free violated"
    # no-tag case
    reason2, prefix2, _ = rep.split_for_repair(ep["turns"][20]["raw_model_output"])
    print("no-tag case:", reason2, "| prefix tail:", repr(prefix2[-60:]))
    print("SELFTEST OK")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--config")
    ap.add_argument("--condition")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--mode", choices=["full", "finalize"], default="full")
    ap.add_argument("--shard", default=None)
    ap.add_argument("--out-root", default=OUT_ROOT_DEFAULT)
    ap.add_argument("--official-dir", default=None, help="finalize: the official unconstrained condition dir to pair against (default: cfg output_dir/condition)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    assert args.config and args.condition, "--config and --condition are required"
    cfg = load_config(args.config)
    if args.condition not in conditions_of(cfg):
        raise RuntimeError(f"STOP: condition {args.condition!r} not in {conditions_of(cfg)}")
    protocol = protocol_of(cfg, args.condition)
    episodes = load_episodes(cfg)
    n_rows = int(cfg["expected_rows"]) if args.limit is None else min(int(cfg["expected_rows"]), args.limit)
    episodes = episodes[:n_rows]
    cfg_name = os.path.basename(cfg["_config_path"]).replace(".yaml", "")
    out_dir = os.path.join(resolve(args.out_root), cfg_name, args.condition)
    os.makedirs(os.path.join(out_dir, "episodes"), exist_ok=True)
    official_dir = resolve(args.official_dir) if args.official_dir else os.path.join(resolve(cfg["output_dir"]), args.condition)

    if args.mode == "finalize":
        done = load_completed(out_dir, args.condition)
        missing = [e["row_idx"] for e in episodes if e["row_idx"] not in done]
        if missing:
            raise RuntimeError(f"STOP: {len(missing)} rows missing: {missing[:10]}...")
        records = [done[e["row_idx"]] for e in episodes]
        run_meta = json.load(open(os.path.join(out_dir, "run_meta.json")))
        m = finalize_metrics(records, cfg, args.condition, run_meta, 0.0)
        m["diagnostic"] = "vocabulary-constrained repair of invalid attempts (evaluation/official/diagnostics/constrained_attempt_rerun.py)"
        write_json_atomic(os.path.join(out_dir, "metrics.json"), m)
        with open(os.path.join(out_dir, "trajectories.jsonl.tmp"), "w") as f:
            for r in records:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
        os.replace(os.path.join(out_dir, "trajectories.jsonl.tmp"), os.path.join(out_dir, "trajectories.jsonl"))
        # paired comparison with the official unconstrained run on the same rows
        off = {}
        for p in glob.glob(os.path.join(official_dir, "episodes", "row_*.json")):
            r = json.load(open(p)); off[r["row_idx"]] = r
        rows = []
        for r in records:
            o = off.get(r["row_idx"])
            reps = r.get("repairs", [])
            same_transcript = (o is not None and [t["transcript_text"] for t in o["turns"]] == [t["transcript_text"] for t in r["turns"]])
            rows.append({"row_idx": r["row_idx"], "vocab_group_id": r["vocab_group_id"], "secret": r["secret_word"], "n_repairs": len(reps),
                         "repair_turns": [x["turn"] for x in reps], "repairs": reps,
                         "constrained": {"attempts": r["attempts"], "solved": r["solved"], "success_at_3": bool(r["success_at"]["3"]), "n_invalid": r["n_invalid"], "n_repeated": r["n_repeated"]},
                         "official": (None if o is None else {"attempts": o["attempts"], "solved": o["solved"], "success_at_3": bool(o["success_at"]["3"]), "n_invalid": o["n_invalid"], "n_repeated": o["n_repeated"]}),
                         "identical_to_official": same_transcript})
        paired = [x for x in rows if x["official"] is not None]
        unrepaired = [x for x in rows if x["n_repairs"] == 0 and x["official"] is not None]
        o_att = [x["official"]["attempts"] for x in paired]; c_att = [x["constrained"]["attempts"] for x in paired]
        summary = {"n_rows": len(rows), "n_paired": len(paired), "rows_with_repairs": sum(x["n_repairs"] > 0 for x in rows),
                   "total_repairs": sum(x["n_repairs"] for x in rows),
                   "repairs_by_reason": {k: sum(1 for x in rows for y in x["repairs"] if y["reason"] == k) for k in ("attempt_not_in_vocabulary", "no_attempt_tag")},
                   "unrepaired_rows_identical_to_official": {"identical": sum(x["identical_to_official"] for x in unrepaired), "of": len(unrepaired)},
                   "official": {"mean_attempts": float(np.mean(o_att)) if paired else None, "solved": sum(x["official"]["solved"] for x in paired),
                                "success_at_3": sum(x["official"]["success_at_3"] for x in paired)},
                   "constrained": {"mean_attempts": float(np.mean(c_att)) if paired else None, "solved": sum(x["constrained"]["solved"] for x in paired),
                                   "success_at_3": sum(x["constrained"]["success_at_3"] for x in paired)},
                   "paired_mean_attempts_diff_constrained_minus_official": float(np.mean(np.array(c_att) - np.array(o_att))) if paired else None,
                   "by_vocab_group": {}}
        for g in sorted({x["vocab_group_id"] for x in paired}):
            xs = [x for x in paired if x["vocab_group_id"] == g]
            summary["by_vocab_group"][g] = {"n": len(xs), "official_solved": sum(x["official"]["solved"] for x in xs), "constrained_solved": sum(x["constrained"]["solved"] for x in xs),
                                            "official_mean_attempts": float(np.mean([x["official"]["attempts"] for x in xs])),
                                            "constrained_mean_attempts": float(np.mean([x["constrained"]["attempts"] for x in xs])), "rows_with_repairs": sum(x["n_repairs"] > 0 for x in xs)}
        write_json_atomic(os.path.join(out_dir, "comparison.json"), {"official_dir": official_dir, "summary": summary, "rows": rows})
        log("FINALIZED (constrained diagnostic) " + json.dumps(summary["constrained"]) + " vs official " + json.dumps(summary["official"]) +
            f" | repairs {summary['total_repairs']} in {summary['rows_with_repairs']} rows | unrepaired rows identical to official: {summary['unrepaired_rows_identical_to_official']}")
        return 0

    shard = None
    if args.shard:
        k, n = (int(x) for x in args.shard.split("/")); shard = (k, n)
    import torch
    torch.manual_seed(int(cfg["decoding"]["seed"]))
    tok = load_tokenizer(cfg)
    tok_fp = tokenizer_fingerprint(tok)
    tok_train_fp, tok_train_dir = training_tokenizer_fingerprint(cfg, args.condition)
    if not same_tokenizer(tok_fp, tok_train_fp):
        raise RuntimeError(f"STOP: evaluation tokenizer != training tokenizer ({tok_train_dir})")
    log(f"loading {args.condition} on {args.device} ...")
    model = load_model(cfg, args.condition, args.device)
    if has_adapter(model) != (not is_base(cfg, args.condition)):
        raise RuntimeError("STOP: adapter presence does not match the condition")
    stop_ids = stop_token_ids(model, tok)
    repairer = AttemptRepairer(model, tok, stop_ids)
    prompts = prompt_info_frozen()["prompts"]
    state = {"vocab": None, "turn": 0, "repairs": []}

    def gen(messages, budget):
        state["turn"] += 1
        g = generate_greedy(model, tok, messages, budget, stop_ids)
        text, info = repairer.repair(messages, g["text"], state["vocab"])
        if info is not None:
            info = {"turn": state["turn"], **info}
            state["repairs"].append(info)
            log(f"    repair turn {state['turn']}: {info['reason']} {info['original_attempt']!r} -> {info['repaired_attempt']!r}")
            g = {**g, "text": text}
        return g

    run_meta = {"diagnostic": "vocabulary-constrained repair of invalid attempts", "script": os.path.relpath(os.path.abspath(__file__), BUNDLE),
                "condition": args.condition, "display": display_of(cfg, args.condition), "protocol": protocol, "rows": n_rows,
                "max_new_tokens": budget_of(cfg, protocol), "adapter_path": adapter_path(cfg, args.condition), "stop_token_ids": stop_ids,
                "tokenizer": tok_fp, "training_tokenizer_dir": tok_train_dir, "decoding": cfg["decoding"], "max_turns": MAX_TURNS,
                "config": cfg["_config_path"], "config_sha256": cfg["_config_sha256"], "official_dir": official_dir,
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if not os.path.exists(os.path.join(out_dir, "run_meta.json")):
        write_json_atomic(os.path.join(out_dir, "run_meta.json"), run_meta)
    done = load_completed(out_dir, args.condition)
    todo = [e for e in episodes if e["row_idx"] not in done and (shard is None or e["row_idx"] % shard[1] == shard[0])]
    log(f"constrained diagnostic{'' if shard is None else f' shard {shard[0]}/{shard[1]}'}: {len(episodes)} rows, {len(done)} complete, {len(todo)} to run -> {out_dir}")
    t0 = time.time()
    for k, ep in enumerate(todo, 1):
        state.update(vocab=list(ep["vocab"]), turn=0, repairs=[])
        rec = run_episode(gen, cfg, prompts, ep, args.condition, protocol)
        rec["repairs"] = list(state["repairs"])
        write_json_atomic(episode_path(out_dir, ep["row_idx"]), rec)
        done[ep["row_idx"]] = rec
        log(f"  row {ep['row_idx']} done ({k}/{len(todo)}, {(time.time() - t0) / k:.0f}s/episode) attempts={rec['attempts']} solved={rec['solved']} "
            f"invalid={rec['n_invalid']} rep={rec['n_repeated']} repairs={len(rec['repairs'])}")
    log(f"done: {len(todo)} rows this process")
    return 0


if __name__ == "__main__":
    sys.exit(main())
