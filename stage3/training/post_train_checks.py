"""Stage-3 post-training checks (single GPU, inside the training job): reload base + adapter, forward loss on the first
``smoke_val_rows`` validation dialogues of EACH source, and a format-generation smoke on three prefixes of each dialogue
(before the first assistant turn, before a middle one, before the final one) judged with the source task's own frozen parser
(circuit: strict <query> / <guess>; movie: v2 split + strict <question> / <recommend>; word: last <attempt> in the vocabulary).
Agreement with the teacher's action is recorded.  Never touches the held-out task or any official row.

    CUDA_VISIBLE_DEVICES=0 python stage3/training/post_train_checks.py --config <yaml>
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys

import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
STAGE3 = os.path.abspath(os.path.join(HERE, ".."))
STAGE2 = "/path/to/REPO_ROOT/stage2"
for p in (HERE, STAGE3):
    if p not in sys.path:
        sys.path.insert(0, p)
from assistant_masking import build_input_and_labels  # noqa: E402
from dataset import load_sft_rows  # noqa: E402
from train_stage3 import resolve  # noqa: E402
sys.path.insert(0, os.path.join(STAGE3, "evaluation", "c_protocol"))
from c_protocol import to_native  # noqa: E402  (Track C: canonical envelope -> native tags before the frozen judges)

BUNDLES = {"circuit": f"{STAGE2}/circuit/hpc_bundle", "movie": f"{STAGE2}/movie/hpc_bundle_movie", "word": f"{STAGE2}/word/hpc_bundle_word"}
_VOCAB_RE = re.compile(r"vocabulary: \[([A-Z, ]+)\]")


def _load(name, path, extra_path):
    if extra_path not in sys.path:
        sys.path.insert(0, extra_path)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parsers(task):
    """(judge(text, is_final, row) -> (ok, parsed_action_text))."""
    b = BUNDLES[task]
    if task == "circuit":
        sf = _load("circuit_sft_format_s3", os.path.join(b, "sft_format.py"), b)

        def judge(text, is_final, row):
            try:
                return (True, sf.parse_guess(text.strip())) if is_final else (True, sf.action_to_query_text(sf.parse_query(text.strip())))
            except ValueError:
                return False, None
        return judge
    if task == "movie":
        sf = _load("movie_sft_format_s3", os.path.join(b, "sft_format.py"), b)
        sf2 = _load("movie_sft_format_v2_s3", os.path.join(b, "sft_format_v2.py"), b)

        def judge(text, is_final, row):
            sp = sf2.split_scratchpad(text)
            try:
                return (True, sf.recommend_text(sf.parse_recommendation(sp["action"]))) if is_final else (True, sf.question_text(*sf.parse_question(sp["action"])))
            except ValueError:
                return False, None
        return judge
    sf = _load("word_sft_format_s3", os.path.join(b, "stage2_word_guess", "sft_format.py"), b)

    def judge(text, is_final, row):
        m = _VOCAB_RE.search(row["messages"][0]["content"])
        vocab = [w.strip() for w in m.group(1).split(",")] if m else []
        try:
            w = sf.parse_attempt(text)
        except ValueError:
            return False, None
        return (w in vocab), sf.attempt_text(w)
    return judge


def teacher_action(task, content, judge, is_final, row):
    ok, act = judge(content, is_final, row)
    return act if ok else None


def canonical_judge(task, judge):
    """Track C: map the canonical envelope to the native tags (state lines -> scratchpad tags, <action> -> the native action tag), then judge."""
    def j(text, is_final, row):
        return judge(to_native(task, text, "final" if is_final else "query")["native_text"], is_final, row)
    return j


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    out = resolve(cfg["output_dir"])
    adapter = os.path.join(out, "adapter_final")
    assert os.path.exists(os.path.join(adapter, "adapter_model.safetensors")), adapter
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    model_ref = os.environ.get("MTP_BASE_MODEL", "").strip() or cfg["model_name_or_path"]
    tok = AutoTokenizer.from_pretrained(model_ref, local_files_only=True)
    tok.pad_token = cfg["pad_token"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(model_ref, dtype=torch.bfloat16 if device == "cuda" else torch.float32, attn_implementation="sdpa", local_files_only=True)
    model = PeftModel.from_pretrained(model, adapter, is_trainable=False).to(device).eval()
    stop_ids = sorted({int(tok.eos_token_id)} | set(x for x in ([model.generation_config.eos_token_id] if isinstance(model.generation_config.eos_token_id, int) else (model.generation_config.eos_token_id or []))))
    n_rows = int(cfg["post_training"]["smoke_val_rows"])
    canonical = bool(cfg.get("canonical", False))
    result = {"sources": {}, "adapter": adapter, "base_model_ref": model_ref, "canonical": canonical}
    for k in ("a", "b"):
        s = cfg["sources"][k]
        task = s["task"]
        rows = load_sft_rows(resolve(s["val_file"]), task, canonical)[:n_rows]
        judge = canonical_judge(task, parsers(task)) if canonical else parsers(task)
        budget = int(cfg["post_training"]["max_new_tokens"][task])
        losses, smoke = [], {"first": [0, 0], "mid": [0, 0], "final": [0, 0]}
        agree = [0, 0]
        for r in rows:
            f = build_input_and_labels(tok, r["messages"], cfg["supervise_eot"])
            with torch.no_grad():
                ids = torch.tensor([f["input_ids"]], device=device)
                lab = torch.tensor([f["labels"]], device=device)
                losses.append(float(model(input_ids=ids, labels=lab).loss))
            a_idx = [i for i, m in enumerate(r["messages"]) if m["role"] == "assistant"]
            probes = {"first": a_idx[0], "final": a_idx[-1]}
            if len(a_idx) > 2:
                probes["mid"] = a_idx[len(a_idx) // 2]
            for name, i in probes.items():
                prefix = r["messages"][:i]
                text = tok.apply_chat_template(prefix, tokenize=False, add_generation_prompt=True)
                enc = tok(text, return_tensors="pt", add_special_tokens=False).to(device)
                with torch.no_grad():
                    gen = model.generate(**enc, max_new_tokens=budget, do_sample=False, num_beams=1, temperature=None, top_p=None, top_k=None,
                                         eos_token_id=stop_ids, pad_token_id=tok.pad_token_id)
                text_out = tok.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
                is_final = i == a_idx[-1] and task != "word"
                ok, act = judge(text_out, is_final, r)
                smoke[name][1] += 1
                smoke[name][0] += int(ok)
                t_act = teacher_action(task, r["messages"][i]["content"], judge, is_final, r)
                agree[1] += 1
                agree[0] += int(ok and t_act is not None and act == t_act)
        counts = {n: v[0] for n, v in smoke.items() if v[1]}
        totals = {n: v[1] for n, v in smoke.items() if v[1]}
        result["sources"][task] = {"forward_loss_mean": sum(losses) / len(losses), "forward_losses": losses, "n_rows": len(rows),
                                   "format_smoke": counts, "format_smoke_totals": totals, "agreement_with_teacher": f"{agree[0]}/{agree[1]}", "max_new_tokens": budget}
        print(f"{task}: forward loss {sum(losses) / len(losses):.4f}; format smoke {counts} of {totals}; teacher agreement {agree[0]}/{agree[1]}", flush=True)
    all_ok = all(v["format_smoke"][n] == v["format_smoke_totals"][n] for v in result["sources"].values() for n in v["format_smoke"])
    any_ok = any(v["format_smoke"][n] > 0 for v in result["sources"].values() for n in v["format_smoke"])
    result["status"] = "PASS" if all_ok else ("PARTIAL" if any_ok else "FAIL")
    with open(os.path.join(out, "smoke_test.json"), "w") as f:
        json.dump(result, f, indent=1)
    print(f"format smoke-test = {result['status']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
