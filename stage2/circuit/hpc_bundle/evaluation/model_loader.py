"""Base / student loading + greedy generation (plan sections 2, 6, 26).

All conditions share ONE tokenizer object, ONE chat template, ONE decoding
config, ONE dtype and ONE attention implementation.  A student is the base
model with its frozen LoRA adapter attached (never merged, never modified).

Conditions come from the evaluation config: ``conditions`` lists them, ``base``
never carries an adapter, ``elbo_eig_student`` uses ``student_adapter`` (the
original two-condition config) and any further student is declared under
``students: {<condition>: {adapter, training_report, training_tokenizer}}``
(multi-condition configs, e.g. the 70B-distilled student).
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from typing import Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)

DEFAULT_CONDITIONS = ["base", "elbo_eig_student"]
CONDITIONS = list(DEFAULT_CONDITIONS)             # the frozen two-condition evaluator (base vs ELBO+EIG)
PAD_TOKEN = "<|finetune_right_pad_id|>"          # same as Job D1 training
PROTOCOLS = ("v1", "s3", "c")   # v1 = the frozen Stage-2 behaviour; s3 = the Stage-3 cross-task protocol (evaluation/s3_protocol.py); c = Track C canonical envelope (evaluation/c_protocol.py)


def resolve(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(BUNDLE, path)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def conditions_of(cfg: dict) -> List[str]:
    conds = list(cfg.get("conditions", DEFAULT_CONDITIONS))
    assert conds and conds[0] == "base" and len(set(conds)) == len(conds), conds
    protos = cfg.get("condition_protocols") or {}
    assert all(c in conds for c in protos), f"condition_protocols names undeclared conditions: {[c for c in protos if c not in conds]}"
    assert all(str(p) in PROTOCOLS for p in protos.values()), f"unknown protocol in condition_protocols: {protos}"
    return conds


def student_info(cfg: dict, condition: str) -> Optional[dict]:
    """{adapter, training_report, training_tokenizer} (resolved paths) for a student; None for base."""
    if condition == "base":
        return None
    students = cfg.get("students") or {}
    if condition in students:
        s = students[condition]
        return {"adapter": resolve(s["adapter"]), "training_report": resolve(s["training_report"]),
                "training_tokenizer": resolve(s["training_tokenizer"]), "display": s.get("display", condition),
                "teacher_source": s.get("teacher_source", "")}
    if condition == "elbo_eig_student" and "student_adapter" in cfg:
        return {"adapter": resolve(cfg["student_adapter"]), "training_report": resolve(cfg["student_training_report"]),
                "training_tokenizer": resolve(cfg["student_training_tokenizer"]),
                "display": "+ ELBO+EIG Distillation", "teacher_source": "ELBO+EIG Bayesian teacher"}
    raise KeyError(f"condition {condition!r} is not declared in the evaluation config")


def adapter_path(cfg: dict, condition: str) -> Optional[str]:
    s = student_info(cfg, condition)
    return None if s is None else s["adapter"]


def protocol_of(cfg: dict, condition: str) -> str:
    """cfg['condition_protocols'][condition]; default 'v1' = byte-identical to the frozen evaluator (Stage 3: 's3')."""
    p = str((cfg.get("condition_protocols") or {}).get(condition, "v1"))
    if p not in PROTOCOLS:
        raise KeyError(f"condition {condition!r}: unknown protocol {p!r} (expected one of {PROTOCOLS})")
    return p


def budgets_of(cfg: dict, condition: str) -> dict:
    """v1: decoding.query_max_new_tokens / final_max_new_tokens (frozen); s3: decoding.budgets.s3.{query,final}_max_new_tokens."""
    d = cfg["decoding"]
    p = protocol_of(cfg, condition)
    if p == "v1":
        return {"query_max_new_tokens": int(d["query_max_new_tokens"]), "final_max_new_tokens": int(d["final_max_new_tokens"])}
    b = d["budgets"][p]
    return {"query_max_new_tokens": int(b["query_max_new_tokens"]), "final_max_new_tokens": int(b["final_max_new_tokens"])}


def load_tokenizer(cfg: dict):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["base_model"], local_files_only=cfg.get("local_files_only", True))
    tok.pad_token = PAD_TOKEN
    tok.padding_side = "left"
    assert tok.pad_token_id is not None and tok.pad_token_id != tok.eos_token_id
    return tok


def tokenizer_fingerprint(tok) -> dict:
    """Hash of the vocabulary/merges + chat template, so 'same tokenizer' is checkable."""
    vocab = json.dumps(tok.get_vocab(), sort_keys=True).encode()
    return {"vocab_sha256": hashlib.sha256(vocab).hexdigest(),
            "chat_template_sha256": hashlib.sha256((tok.chat_template or "").encode()).hexdigest(),
            "eos_token": tok.eos_token, "eos_token_id": tok.eos_token_id,
            "pad_token": tok.pad_token, "pad_token_id": tok.pad_token_id, "vocab_size": len(tok)}


def stop_token_ids(model, tok) -> List[int]:
    ids = {int(tok.eos_token_id)}
    g = getattr(model.generation_config, "eos_token_id", None)
    if g is not None:
        ids.update(int(x) for x in (g if isinstance(g, (list, tuple)) else [g]))
    return sorted(ids)


def load_model(cfg: dict, condition: str, device: str = "cuda"):
    """condition='base' -> plain Llama; any student -> base + its frozen adapter."""
    import torch
    from transformers import AutoModelForCausalLM
    assert condition in conditions_of(cfg), condition
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[cfg["decoding"]["dtype"]]
    model = AutoModelForCausalLM.from_pretrained(
        cfg["base_model"], dtype=dtype, attn_implementation=cfg["decoding"]["attn_implementation"],
        local_files_only=cfg.get("local_files_only", True))
    adapter = adapter_path(cfg, condition)
    if condition == "elbo_eig_student":
        assert adapter is not None, "the ELBO+EIG student must carry its frozen adapter"
    if adapter is not None:                        # students only; base never enters this branch
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def has_adapter(model) -> bool:
    return any("lora" in n.lower() for n, _ in model.named_modules())


@__import__("torch").no_grad()
def generate_greedy(model, tok, messages: List[dict], max_new_tokens: int, stop_ids: List[int]) -> Dict[str, object]:
    """Render with the chat template (add_generation_prompt=True, as in training),
    greedy-decode, return the decoded continuation + token counts."""
    import torch
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
                         temperature=None, top_p=None, top_k=None,
                         eos_token_id=stop_ids, pad_token_id=tok.pad_token_id)
    gen = out[0, enc["input_ids"].shape[1]:]
    hit_stop = bool(len(gen) and int(gen[-1]) in stop_ids)
    return {"text": tok.decode(gen, skip_special_tokens=True),
            "prompt_tokens": int(enc["input_ids"].shape[1]), "new_tokens": int(len(gen)),
            "hit_stop": hit_stop, "truncated": (not hit_stop) and len(gen) >= max_new_tokens}


def environment_versions() -> dict:
    import numpy
    import torch
    out = {"python": platform.python_version(), "torch": torch.__version__,
           "cuda": torch.version.cuda, "numpy": numpy.__version__,
           "hostname": platform.node()}
    for name in ("transformers", "peft", "tokenizers", "scipy", "safetensors", "accelerate"):
        try:
            out[name] = __import__(name).__version__
        except Exception:
            out[name] = None
    if torch.cuda.is_available():
        out["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return out
