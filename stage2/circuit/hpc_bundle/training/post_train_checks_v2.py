"""Post-training checks for a v2 (belief-scratchpad) student: reload base + adapter, one forward pass, and a format
smoke test on the first ``post_training.smoke_val_rows`` SYNTHETIC validation rows (never the official rows).
A probe is well-formed iff it is a well-formed <belief>(24 numbers)</belief> followed by a newline and the strict v1
<query> (or <guess> for the final probe); the v1 regexes are applied to the text after the belief.  Writes
<out_dir>/smoke_test.json with the same keys as the v1 checks plus belief statistics.

    python training/post_train_checks_v2.py --config <yaml>
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

import torch
import yaml
from tqdm.auto import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)
import train_sft_v2  # noqa: E402,F401  (patches: v2 schema accepted by dataset.load_sft_rows)
from assistant_masking import build_input_and_labels  # noqa: E402
from dataset import load_sft_rows  # noqa: E402
from sft_format_v2 import guess_belief_consistency, split_scratchpad  # noqa: E402

QUERY_RE = re.compile(r"^<query>[ABC]\([01],[01],[01]\)</query>$")
GUESS_RE = re.compile(r"^<guess>[01]{24}</guess>$")


def resolve(p):
    return p if os.path.isabs(p) else os.path.join(BUNDLE, p)


def generate(model, tok, messages, max_new_tokens):
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                             eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def judge(text: str, final: bool) -> dict:
    sp = split_scratchpad(text)
    belief_ok = sp["belief_values"] is not None
    act_ok = bool((GUESS_RE if final else QUERY_RE).match(sp["action"]))
    out = {"belief_ok": belief_ok, "action_ok": act_ok, "well_formed": belief_ok and act_ok}
    if final and act_ok:
        out["guess_consistent"] = guess_belief_consistency(sp["belief_values"], sp["action"][7:31])["consistent"]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    out_dir = resolve(cfg["output_dir"])
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(os.path.join(out_dir, "tokenizer"))
    base = AutoModelForCausalLM.from_pretrained(cfg["model_name_or_path"], dtype=torch.bfloat16,
                                                local_files_only=cfg.get("local_files_only", True)).to(dev)
    model = PeftModel.from_pretrained(base, os.path.join(out_dir, "adapter_final")).to(dev).eval()
    res = {"loadability": "PASS", "device": dev, "variant": "v2"}
    rows = load_sft_rows(resolve(cfg["val_file"]))[: cfg["post_training"]["smoke_val_rows"]]
    f = build_input_and_labels(tok, rows[0]["messages"], cfg["supervise_eot"])
    with torch.no_grad():
        out = model(input_ids=torch.tensor([f["input_ids"]], device=dev), labels=torch.tensor([f["labels"]], device=dev))
    res["forward_pass_loss_val_row0"] = float(out.loss)
    n_ok = {"first_query": 0, "mid_query": 0, "final_guess": 0}
    n_belief = {"first_query": 0, "mid_query": 0, "final_guess": 0}
    n_cons = 0
    n_match = {"first_query": 0, "mid_query": 0, "final_guess": 0}
    samples = []
    mx = cfg["post_training"]["max_new_tokens"]
    for r in tqdm(rows, desc="format smoke test (v2)", dynamic_ncols=True):
        m = r["messages"]
        g1 = generate(model, tok, m[:2], mx)
        g2 = generate(model, tok, m[:2 + 2 * 9], mx)
        g3 = generate(model, tok, m[:-1], mx)
        j1, j2, j3 = judge(g1, False), judge(g2, False), judge(g3, True)
        for k, j in (("first_query", j1), ("mid_query", j2), ("final_guess", j3)):
            n_ok[k] += j["well_formed"]
            n_belief[k] += j["belief_ok"]
        n_cons += bool(j3.get("guess_consistent"))
        n_match["first_query"] += split_scratchpad(g1)["action"] == split_scratchpad(m[2]["content"])["action"]
        n_match["mid_query"] += split_scratchpad(g2)["action"] == split_scratchpad(m[2 + 2 * 9]["content"])["action"]
        n_match["final_guess"] += split_scratchpad(g3)["action"] == split_scratchpad(m[-1]["content"])["action"]
        samples.append({"episode_id": r["episode_id"], "first_query": g1, "mid_query": g2, "final_guess": g3,
                        "teacher_first_query": m[2]["content"], "teacher_final_guess": m[-1]["content"]})
    res["format_smoke"] = {"rows": len(rows), "well_formed": n_ok, "belief_well_formed": n_belief,
                           "action_equals_teacher": n_match, "final_guess_consistent_with_belief": n_cons, "samples": samples}
    res["format_smoke_status"] = "PASS" if all(v == len(rows) for v in n_ok.values()) else \
        ("PARTIAL" if sum(n_ok.values()) > 0 else "FAIL")
    res["official_test_used"] = False
    with open(os.path.join(out_dir, "smoke_test.json"), "w") as fo:
        json.dump(res, fo, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "format_smoke"}, indent=1))
    print("well-formed:", n_ok, "belief ok:", n_belief, "action == teacher:", n_match, "final consistent:", n_cons, "of", len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
