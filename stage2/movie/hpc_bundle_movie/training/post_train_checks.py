"""Post-training sanity checks (plan section 17; circuit plan section 24): reload base + adapter,
forward loss on the first ``smoke_val_rows`` SYNTHETIC validation dialogues, and a format-generation
smoke test on three prefixes of each of them.  Never touches the frozen benchmark rows.  Single GPU.

    python training/post_train_checks.py --config <yaml>

Movie version of stage2/circuit/hpc_bundle/training/post_train_checks.py: the three prefixes end
before assistant question 1, before question 6 and before the final recommendation; outputs are
judged with the bundle's sft_format parsers (a valid <question> over two DIFFERENT seen titles of the
episode, a valid <recommend> of an UNSEEN title) instead of the circuit regexes; max_new_tokens 48 for
questions and 32 for the recommendation (D9); the recommendation agreement with the teacher's target
is recorded.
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
from dataset import load_sft_rows, titles_from_config_message  # noqa: E402
from sft_format import parse_question, parse_recommendation  # noqa: E402
from sft_format_v2 import parse_belief, parse_scores, split_scratchpad  # noqa: E402

PREFIX_BEFORE_Q1 = 2                  # system + configuration
PREFIX_BEFORE_Q6 = 2 + 2 * 5          # + 5 (question, answer) pairs
SMOKE_KEYS = ("first_question", "mid_question", "final_recommendation")


def resolve(p):
    return p if os.path.isabs(p) else os.path.join(BUNDLE, p)


def judge_question(text: str, seen_titles) -> dict:
    """Valid iff it parses as <question>Would you prefer watching A over B?</question> with A != B both seen."""
    try:
        a, b = parse_question(text, seen_titles)
    except ValueError as e:
        return {"valid": False, "reason": str(e)[:200]}
    if a == b:
        return {"valid": False, "reason": "A == B", "pair": [a, b]}
    return {"valid": True, "pair": [a, b]}


def judge_recommendation(text: str, unseen_titles) -> dict:
    """Valid iff it parses as <recommend>TITLE</recommend> with TITLE in the unseen list."""
    try:
        t = parse_recommendation(text)
    except ValueError as e:
        return {"valid": False, "reason": str(e)[:200]}
    if t not in set(unseen_titles):
        return {"valid": False, "reason": "title not in the unseen list", "title": t}
    return {"valid": True, "title": t}


def judge_question_v2(text: str, seen_titles) -> dict:
    """v2 protocol: <belief> (8 numbers in [0, 0.9]) then the v1 question; the action is judged by the v1 rule."""
    sp = split_scratchpad(text)
    j = judge_question(sp["action"], seen_titles)
    try:
        parse_belief(sp["belief"] or "")
        j["belief_ok"] = True
    except ValueError as e:
        j["belief_ok"] = False
        j["belief_reason"] = str(e)[:120]
    return j


def judge_recommendation_v2(text: str, unseen_titles) -> dict:
    """v2 protocol: <belief> + <scores> (40 unseen titles, listed order) then the v1 recommendation."""
    sp = split_scratchpad(text)
    j = judge_recommendation(sp["action"], unseen_titles)
    try:
        parse_belief(sp["belief"] or "")
        j["belief_ok"] = True
    except ValueError as e:
        j["belief_ok"] = False
        j["belief_reason"] = str(e)[:120]
    try:
        sc = parse_scores(sp["scores"] or "", unseen_titles)
        j["scores_ok"] = True
        best = max(v for _, v in sc)
        j["recommend_is_argmax_of_scores"] = bool(j.get("valid") and j.get("title") in {t for t, v in sc if v == best})
    except ValueError as e:
        j["scores_ok"] = False
        j["scores_reason"] = str(e)[:120]
        j["recommend_is_argmax_of_scores"] = False
    return j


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
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(os.path.join(out_dir, "tokenizer"))
    base = AutoModelForCausalLM.from_pretrained(cfg["model_name_or_path"], dtype=torch.bfloat16,
                                                local_files_only=cfg.get("local_files_only", True)).to(dev)
    model = PeftModel.from_pretrained(base, os.path.join(out_dir, "adapter_final")).to(dev).eval()
    res = {"loadability": "PASS", "device": dev}
    pt = cfg["post_training"]
    rows = load_sft_rows(resolve(cfg["val_file"]))[: pt["smoke_val_rows"]]
    # 1. forward loss on the smoke rows (assistant-only labels)
    losses = []
    for r in tqdm(rows, desc="forward loss", dynamic_ncols=True):
        f = build_input_and_labels(tok, r["messages"], cfg["supervise_eot"])
        with torch.no_grad():
            out = model(input_ids=torch.tensor([f["input_ids"]], device=dev), labels=torch.tensor([f["labels"]], device=dev))
        losses.append(float(out.loss))
    res["forward_pass_loss_val_row0"] = losses[0]
    res["forward_pass_loss_val_rows"] = losses
    res["forward_pass_loss_val_mean"] = sum(losses) / len(losses)
    # 2. format generation smoke test (before question 1, before question 6, before the recommendation)
    n_ok = {k: 0 for k in SMOKE_KEYS}
    n_agree = 0
    samples = []
    protocol = str(cfg.get("protocol", "v1"))
    v2 = protocol == "v2"
    n_v2 = {"belief_first": 0, "belief_mid": 0, "belief_final": 0, "scores_final": 0, "recommend_is_argmax_of_scores": 0}
    mq, mr = int(pt["max_new_tokens_question"]), int(pt["max_new_tokens_recommend"])
    for r in tqdm(rows, desc="format smoke test", dynamic_ncols=True):
        m = r["messages"]
        titles = titles_from_config_message(m[1]["content"])
        g1 = generate(model, tok, m[:PREFIX_BEFORE_Q1], mq)
        g2 = generate(model, tok, m[:PREFIX_BEFORE_Q6], mq)
        g3 = generate(model, tok, m[:-1], mr)
        if v2:
            j1, j2 = judge_question_v2(g1, titles["seen"]), judge_question_v2(g2, titles["seen"])
            j3 = judge_recommendation_v2(g3, titles["unseen"])
            n_v2["belief_first"] += j1["belief_ok"]
            n_v2["belief_mid"] += j2["belief_ok"]
            n_v2["belief_final"] += j3["belief_ok"]
            n_v2["scores_final"] += j3["scores_ok"]
            n_v2["recommend_is_argmax_of_scores"] += j3["recommend_is_argmax_of_scores"]
            teacher_final = parse_recommendation(split_scratchpad(m[-1]["content"])["action"])
        else:
            j1, j2 = judge_question(g1, titles["seen"]), judge_question(g2, titles["seen"])
            j3 = judge_recommendation(g3, titles["unseen"])
            teacher_final = parse_recommendation(m[-1]["content"])
        agree = bool(j3["valid"] and j3["title"] == teacher_final)
        n_ok["first_question"] += j1["valid"]
        n_ok["mid_question"] += j2["valid"]
        n_ok["final_recommendation"] += j3["valid"]
        n_agree += agree
        samples.append({"episode_id": r["episode_id"], "first_question": g1, "mid_question": g2,
                        "final_recommendation": g3, "judge": {"first_question": j1, "mid_question": j2, "final_recommendation": j3},
                        "teacher_first_question": m[PREFIX_BEFORE_Q1]["content"],
                        "teacher_sixth_question": m[PREFIX_BEFORE_Q6]["content"],
                        "teacher_final_recommendation": m[-1]["content"], "recommendation_agrees_with_teacher": agree})
    res["format_smoke"] = {"rows": len(rows), "well_formed": n_ok, "recommendation_agreement_with_teacher": n_agree,
                           "max_new_tokens": {"question": mq, "recommend": mr}, "protocol": protocol,
                           "scratchpad_well_formed": n_v2 if v2 else None, "samples": samples}
    res["format_smoke_status"] = "PASS" if all(v == len(rows) for v in n_ok.values()) else \
        ("PARTIAL" if sum(n_ok.values()) > 0 else "FAIL")
    res["official_test_used"] = False
    with open(os.path.join(out_dir, "smoke_test.json"), "w") as fo:
        json.dump(res, fo, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "format_smoke"}, indent=1))
    print("well-formed:", n_ok, "of", len(rows), "| recommendation agreement with teacher:", n_agree, "of", len(rows))
    if v2:
        print("v2 scratchpad well-formed:", n_v2, "of", len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
