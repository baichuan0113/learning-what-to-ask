"""Post-training sanity checks (plan section 24): reload base + adapter, one
forward pass, and a format-generation smoke test on a fixed subset of the
SYNTHETIC validation set.  Never touches the official 300 rows.  Single GPU.

    python training/post_train_checks.py --config <yaml>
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
from assistant_masking import build_input_and_labels  # noqa: E402
from dataset import load_sft_rows  # noqa: E402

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
    res = {"loadability": "PASS", "device": dev}
    rows = load_sft_rows(resolve(cfg["val_file"]))[: cfg["post_training"]["smoke_val_rows"]]
    # 24.1 forward pass
    f = build_input_and_labels(tok, rows[0]["messages"], cfg["supervise_eot"])
    with torch.no_grad():
        out = model(input_ids=torch.tensor([f["input_ids"]], device=dev), labels=torch.tensor([f["labels"]], device=dev))
    res["forward_pass_loss_val_row0"] = float(out.loss)
    # 24.2 format generation smoke test (first query, mid-dialogue query, final guess)
    n_ok = {"first_query": 0, "mid_query": 0, "final_guess": 0}
    samples = []
    mx = cfg["post_training"]["max_new_tokens"]
    for r in tqdm(rows, desc="format smoke test", dynamic_ncols=True):
        m = r["messages"]
        g1 = generate(model, tok, m[:2], mx)                # system + config -> first query
        g2 = generate(model, tok, m[:2 + 2 * 9], mx)        # after 9 query/answer pairs -> 10th query
        g3 = generate(model, tok, m[:-1], mx)               # all 18 pairs + last-turn prompt -> guess
        n_ok["first_query"] += bool(QUERY_RE.match(g1))
        n_ok["mid_query"] += bool(QUERY_RE.match(g2))
        n_ok["final_guess"] += bool(GUESS_RE.match(g3))
        samples.append({"episode_id": r["episode_id"], "first_query": g1, "mid_query": g2, "final_guess": g3,
                        "teacher_first_query": m[2]["content"], "teacher_final_guess": m[-1]["content"]})
    res["format_smoke"] = {"rows": len(rows), "well_formed": n_ok, "samples": samples}
    res["format_smoke_status"] = "PASS" if all(v == len(rows) for v in n_ok.values()) else \
        ("PARTIAL" if sum(n_ok.values()) > 0 else "FAIL")
    res["official_test_used"] = False
    with open(os.path.join(out_dir, "smoke_test.json"), "w") as fo:
        json.dump(res, fo, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "format_smoke"}, indent=1))
    print("well-formed:", n_ok, "of", len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
