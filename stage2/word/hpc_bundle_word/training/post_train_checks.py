"""Post-training sanity checks (word plan D7; port of the movie post_train_checks.py): reload base + adapter, forward loss
on the first ``smoke_val_rows`` SYNTHETIC validation dialogues, and a format-generation smoke test on three prefixes of
each: before attempt 1, before attempt 2 (when the dialogue has one) and before the final attempt.  Outputs are judged
with the bundle's sft_format parsers: a well-formed <attempt> of a vocabulary word; for the scratchpad variant the
written <candidates> must parse and equal the exact consistent set of the prefix; the guess agreement with the teacher
is recorded.  Never touches the official rows.  Single GPU.

    python training/post_train_checks.py --config <yaml>
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import yaml
from tqdm.auto import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)
from assistant_masking import build_input_and_labels  # noqa: E402
from dataset import load_sft_rows, vocab_from_instruction  # noqa: E402
from backbones import describe as describe_tokenizer  # noqa: E402  (2026-11-10 second backbone)
from base_model_guard import checked_base_model_ref  # noqa: E402  (2026-11-10: guarded MTP_BASE_MODEL override)
from stage2_word_guess.master_traces import consistent_set  # noqa: E402
from stage2_word_guess.sft_format import parse_attempt, parse_candidates, split_scratchpad  # noqa: E402
from stage2_word_guess.sft_format_v2 import (VARIANT_V2, parse_candidates_v2, parse_check_line, parse_feedback_line,  # noqa: E402
                                             split_scratchpad_v2)
from stage1_word_guess.feedback import COLOR_NAMES, encode, wordle_feedback  # noqa: E402

SMOKE_KEYS = ("first_attempt", "second_attempt", "final_attempt")
_NAME_TO_CODE = {v: k for k, v in COLOR_NAMES.items()}
SCRATCHPAD_VARIANTS = ("scratchpad", VARIANT_V2)


def previous_turn_of(messages) -> dict | None:
    """For a prefix ending with a user feedback message: the previous assistant turn's written candidates, guess and feedback ints."""
    if len(messages) < 3:
        return None
    a, u = messages[-2]["content"], messages[-1]["content"]
    sp = split_scratchpad_v2(a) if a.startswith("<feedback>") else split_scratchpad(a)
    try:
        words = parse_candidates_v2(sp["candidates"]) if sp["candidates"] else None
    except ValueError:
        words = None
    fb = [_NAME_TO_CODE[x.strip()] for x in u.split(",")]
    return {"words": words, "guess": parse_attempt(sp["action"]), "feedback": fb}


def resolve(p):
    return p if os.path.isabs(p) else os.path.join(BUNDLE, p)


def history_of(messages) -> list:
    """[(guess, feedback_code)] of a message prefix ending with a user feedback message."""
    hist = []
    for k in range(1, len(messages) - 1, 2):
        g = parse_attempt(split_scratchpad(messages[k]["content"])["action"])
        fb = [_NAME_TO_CODE[x.strip()] for x in messages[k + 1]["content"].split(",")]
        hist.append((g, encode(fb)))
    return hist


def judge(text: str, vocab, exact_set_idx, variant: str, teacher_guess: str, prev: dict | None = None) -> dict:
    sp = split_scratchpad(text)
    out = {"valid": False, "candidates_ok": None, "candidates_equal_exact": None, "agree": False}
    try:
        g = parse_attempt(sp["action"])
    except ValueError as e:
        out["reason"] = str(e)[:120]
        return out
    out["guess"] = g
    out["valid"] = g in vocab
    if not out["valid"]:
        out["reason"] = "guess not in the vocabulary"
    out["agree"] = bool(out["valid"] and g == teacher_guess)
    if variant == "scratchpad":
        try:
            c = parse_candidates(sp["candidates"] or "")
            out["candidates_ok"] = True
            out["candidates_equal_exact"] = c == [vocab[i] for i in exact_set_idx]
        except ValueError as e:
            out["candidates_ok"] = False
            out["candidates_equal_exact"] = False
            out["candidates_reason"] = str(e)[:120]
    elif variant == VARIANT_V2:
        sp2 = split_scratchpad_v2(text)
        try:
            c = parse_candidates_v2(sp2["candidates"] or "")
            out["candidates_ok"] = True
            out["candidates_equal_exact"] = c == [vocab[i] for i in exact_set_idx]
        except ValueError as e:
            out["candidates_ok"] = False
            out["candidates_equal_exact"] = False
            out["candidates_reason"] = str(e)[:120]
        out["feedback_ok"] = out["check_ok"] = None
        out["check_verdict_accuracy"] = None
        if prev is not None:                                    # turn >= 2: judge the feedback and check lines against the exact rule
            try:
                pairs = parse_feedback_line(sp2["feedback"] or "")
                out["feedback_ok"] = pairs == [(prev["guess"][i], COLOR_NAMES[prev["feedback"][i]]) for i in range(5)]
            except ValueError:
                out["feedback_ok"] = False
            try:
                entries = parse_check_line(sp2["check"] or "")
                out["check_ok"] = True
                code = encode(prev["feedback"])
                if entries:
                    out["check_verdict_accuracy"] = sum((v == "ok") == (encode(wordle_feedback(w, prev["guess"])) == code) for w, _, v in entries) / len(entries)
                out["check_covers_previous"] = (prev["words"] is not None and [w for w, _, _ in entries] == prev["words"])
            except ValueError:
                out["check_ok"] = False
    return out


def generate(model, tok, messages, max_new_tokens):
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                             eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    out_dir = resolve(cfg["output_dir"])
    assert "official" not in cfg["val_file"]
    variant = str(cfg.get("variant", "scratchpad"))
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model_ref = checked_base_model_ref(cfg["model_name_or_path"])                 # logged; STOPs on an unapproved MTP_BASE_MODEL swap
    tok = AutoTokenizer.from_pretrained(os.path.join(out_dir, "tokenizer"))       # the tokenizer saved by training (chat template + pad token included)
    print("training tokenizer:", describe_tokenizer(tok), flush=True)
    assert tok.pad_token_id is not None and tok.pad_token_id != tok.eos_token_id, "saved training tokenizer: pad must exist and differ from eos"
    base = AutoModelForCausalLM.from_pretrained(model_ref, dtype=torch.bfloat16, local_files_only=cfg.get("local_files_only", True)).to(dev)
    model = PeftModel.from_pretrained(base, os.path.join(out_dir, "adapter_final")).to(dev).eval()
    res = {"loadability": "PASS", "device": dev, "base_model_ref": model_ref, "variant": variant, "tokenizer": describe_tokenizer(tok)}
    pt = cfg["post_training"]
    rows = load_sft_rows(resolve(cfg["val_file"]))[: pt["smoke_val_rows"]]
    losses = []
    for r in tqdm(rows, desc="forward loss", dynamic_ncols=True):
        f = build_input_and_labels(tok, r["messages"], cfg["supervise_eot"])
        with torch.no_grad():
            out = model(input_ids=torch.tensor([f["input_ids"]], device=dev), labels=torch.tensor([f["labels"]], device=dev))
        losses.append(float(out.loss))
    res["forward_pass_loss_val_row0"] = losses[0]
    res["forward_pass_loss_val_rows"] = losses
    res["forward_pass_loss_val_mean"] = sum(losses) / len(losses)
    n_ok = {k: 0 for k in SMOKE_KEYS}
    n_prefix = {k: 0 for k in SMOKE_KEYS}
    n_cand_ok = n_cand_eq = n_agree = n_judged = n_fb_ok = 0
    check_acc = []
    samples = []
    mx = int(pt["max_new_tokens"])
    for r in tqdm(rows, desc="format smoke test", dynamic_ncols=True):
        m = r["messages"]
        vocab = vocab_from_instruction(m[0]["content"])
        prefixes = {"first_attempt": 1, "final_attempt": len(m) - 1}
        if len(m) >= 4:
            prefixes["second_attempt"] = 3
        sample = {"episode_id": r["episode_id"], "n_messages": len(m), "outputs": {}}
        for key in SMOKE_KEYS:
            if key not in prefixes:
                continue
            k = prefixes[key]
            if key == "second_attempt" and k == len(m) - 1:
                continue                                        # identical to the final prefix of a 2-attempt dialogue
            pre = m[:k]
            ex = consistent_set(vocab, history_of(pre))
            teacher_guess = parse_attempt(m[k]["content"])                       # LAST <attempt> tag (v1 and v2 turns alike)
            g = generate(model, tok, pre, mx)
            j = judge(g, vocab, ex, variant, teacher_guess, previous_turn_of(pre) if variant == VARIANT_V2 else None)
            n_prefix[key] += 1
            n_ok[key] += int(j["valid"])
            n_judged += 1
            n_agree += int(j["agree"])
            if variant in SCRATCHPAD_VARIANTS:
                n_cand_ok += int(bool(j["candidates_ok"]))
                n_cand_eq += int(bool(j["candidates_equal_exact"]))
            if variant == VARIANT_V2 and j.get("check_verdict_accuracy") is not None:
                check_acc.append(float(j["check_verdict_accuracy"]))
                n_fb_ok += int(bool(j.get("feedback_ok")))
            sample["outputs"][key] = {"model": g, "teacher": m[k]["content"], "judge": j}
        samples.append(sample)
    res["format_smoke"] = {"rows": len(rows), "well_formed": n_ok, "prefixes_judged": n_prefix, "n_judged": n_judged,
                           "candidates_well_formed": (n_cand_ok if variant in SCRATCHPAD_VARIANTS else None),
                           "candidates_equal_exact": (n_cand_eq if variant in SCRATCHPAD_VARIANTS else None),
                           "check_verdict_accuracy_mean": (sum(check_acc) / len(check_acc) if check_acc else None),
                           "check_prefixes_judged": (len(check_acc) if variant == VARIANT_V2 else None),
                           "feedback_line_correct": (n_fb_ok if variant == VARIANT_V2 else None),
                           "guess_agreement_with_teacher": n_agree, "max_new_tokens": mx, "variant": variant, "samples": samples}
    res["format_smoke_status"] = "PASS" if all(n_ok[k] == n_prefix[k] for k in SMOKE_KEYS) else ("PARTIAL" if sum(n_ok.values()) > 0 else "FAIL")
    res["official_test_used"] = False
    with open(os.path.join(out_dir, "smoke_test.json"), "w") as fo:
        json.dump(res, fo, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "format_smoke"}, indent=1))
    print("well-formed:", n_ok, "of", n_prefix, "| candidates ok/equal:", n_cand_ok, n_cand_eq, "| guess agreement:", n_agree, "of", n_judged)
    return 0


if __name__ == "__main__":
    sys.exit(main())
