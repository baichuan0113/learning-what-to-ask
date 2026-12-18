"""Base / student loading + greedy generation (port of the movie model_loader.py).  All conditions share ONE tokenizer,
ONE chat template, ONE decoding config, ONE dtype and ONE attention implementation.  A student = the base model with its
frozen LoRA adapter attached (never merged).  The base model reference is resolved through MTP_BASE_MODEL.

2026-11-10 (rebuttal, second student backbone): load_tokenizer applies cfg['decoding']['chat_template'] / ['pad_token'] through
backbones.configure_tokenizer (defaults = the frozen Llama values), and model_ref_of guards the MTP_BASE_MODEL override
(base_model_guard.py: it must be unset or equal to cfg['base_model'] unless MTP_ALLOW_BASE_MODEL_OVERRIDE=1)."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from typing import Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)
from backbones import configure_tokenizer  # noqa: E402  (2026-11-10 second backbone)
from base_model_guard import checked_base_model_ref  # noqa: E402  (guarded MTP_BASE_MODEL override)

PAD_TOKEN = "<|finetune_right_pad_id|>"   # default = the frozen Llama value; cfg['decoding']['pad_token'] overrides it (Qwen3: <|endoftext|>)
PROTOCOLS = ("v1", "v2", "s3", "c")   # s3 = the Stage-3 cross-task protocol (s3_protocol.py): foreign scratchpad tags stripped, v2 path; c = Track C canonical envelope (c_protocol.py)


def resolve(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(BUNDLE, path)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_base(cfg: dict, condition: str) -> bool:
    return condition not in (cfg.get("students") or {})


def conditions_of(cfg: dict) -> List[str]:
    conds = list(cfg["conditions"])
    assert conds and len(set(conds)) == len(conds), conds
    if cfg.get("require_base_first", True):
        assert is_base(cfg, conds[0]), "the first condition must be the base (no adapter)"
    for c in conds:
        if not is_base(cfg, c):
            s = cfg["students"][c]
            for k in ("adapter", "training_report", "training_tokenizer", "teacher"):
                assert k in s, f"student {c} lacks {k}"
    return conds


def student_info(cfg: dict, condition: str) -> Optional[dict]:
    if is_base(cfg, condition):
        return None
    s = cfg["students"][condition]
    protocol = str(s.get("protocol", "v1"))
    assert protocol in PROTOCOLS, f"student {condition}: protocol {protocol!r} not in {PROTOCOLS}"
    return {"adapter": resolve(s["adapter"]), "training_report": resolve(s["training_report"]), "training_tokenizer": resolve(s["training_tokenizer"]),
            "display": s.get("display", condition), "teacher_source": s.get("teacher_source", ""), "teacher": s.get("teacher", ""), "protocol": protocol}


def protocol_of(cfg: dict, condition: str) -> str:
    """'v1' (candidates scratchpad / action-only / base) or 'v2' (letter-level scratchpad: feedback + check + spelled candidates);
    a base-like condition uses cfg['base_protocol'] (default 'v1'; Stage 3 sets 's3')."""
    if is_base(cfg, condition):
        p = str(cfg.get("base_protocol", "v1"))
        assert p in PROTOCOLS, f"base_protocol {p!r} not in {PROTOCOLS}"
        return p
    return student_info(cfg, condition)["protocol"]


def adapter_path(cfg: dict, condition: str) -> Optional[str]:
    s = student_info(cfg, condition)
    return None if s is None else s["adapter"]


def display_of(cfg: dict, condition: str) -> str:
    if is_base(cfg, condition):
        return cfg.get("base_display", "Base " + os.path.basename(str(cfg.get("base_model", "Llama-3.1-8B-Instruct")).rstrip("/")))   # unchanged for the Llama configs
    return student_info(cfg, condition)["display"]


def teacher_source_of(cfg: dict, condition: str) -> str:
    return "none" if is_base(cfg, condition) else student_info(cfg, condition)["teacher_source"]


def model_ref_of(cfg: dict) -> str:
    """MTP_BASE_MODEL (if set) or cfg['base_model']; raises when the override differs from the config (unless MTP_ALLOW_BASE_MODEL_OVERRIDE=1)."""
    return checked_base_model_ref(cfg["base_model"], log=None)


def load_tokenizer(cfg: dict):
    from transformers import AutoTokenizer
    """2026-11-10: pad token and chat template come from cfg['decoding'] (defaults = the frozen Llama values), so a second
    backbone (Qwen3: pad <|endoftext|>, fixed ChatML non-thinking template) renders exactly as its students were trained;
    the fingerprint comparison with every student's saved training tokenizer (evaluator + preflight) stays the safety net."""
    d = cfg.get("decoding") or {}
    tok = AutoTokenizer.from_pretrained(model_ref_of(cfg), local_files_only=cfg.get("local_files_only", True))
    configure_tokenizer(tok, d.get("chat_template", "model_default"), d.get("pad_token", PAD_TOKEN), padding_side="left")   # asserts pad != eos
    return tok


def load_training_tokenizer(path: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path, local_files_only=True)


def tokenizer_fingerprint(tok) -> dict:
    vocab = json.dumps(tok.get_vocab(), sort_keys=True).encode()
    return {"vocab_sha256": hashlib.sha256(vocab).hexdigest(),
            "chat_template_sha256": hashlib.sha256((tok.chat_template or "").encode()).hexdigest(),
            "eos_token": tok.eos_token, "eos_token_id": tok.eos_token_id, "pad_token": tok.pad_token, "pad_token_id": tok.pad_token_id,
            "vocab_size": len(tok)}


def same_tokenizer(fp_a: dict, fp_b: dict) -> bool:
    return fp_a["vocab_sha256"] == fp_b["vocab_sha256"] and fp_a["chat_template_sha256"] == fp_b["chat_template_sha256"]


def stop_token_ids(model, tok) -> List[int]:
    ids = {int(tok.eos_token_id)}
    g = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if g is not None:
        ids.update(int(x) for x in (g if isinstance(g, (list, tuple)) else [g]))
    return sorted(ids)


def load_model(cfg: dict, condition: str, device: str = "cuda"):
    import torch
    from transformers import AutoModelForCausalLM
    assert condition in conditions_of(cfg), condition
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[cfg["decoding"]["dtype"]]
    model = AutoModelForCausalLM.from_pretrained(model_ref_of(cfg), dtype=dtype, attn_implementation=cfg["decoding"]["attn_implementation"],
                                                 local_files_only=cfg.get("local_files_only", True))
    adapter = adapter_path(cfg, condition)
    if adapter is not None:
        for fn in ("adapter_config.json", "adapter_model.safetensors"):
            if not os.path.exists(os.path.join(adapter, fn)):
                raise RuntimeError(f"STOP: adapter file missing for {condition}: {os.path.join(adapter, fn)}")
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def has_adapter(model) -> bool:
    return any("lora" in n.lower() for n, _ in model.named_modules())


def generate_greedy(model, tok, messages: List[dict], max_new_tokens: int, stop_ids: List[int]) -> Dict[str, object]:
    import torch
    with torch.no_grad():
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1, temperature=None, top_p=None, top_k=None,
                             eos_token_id=stop_ids, pad_token_id=tok.pad_token_id)
        gen = out[0, enc["input_ids"].shape[1]:]
        hit_stop = bool(len(gen) and int(gen[-1]) in stop_ids)
        return {"text": tok.decode(gen, skip_special_tokens=True), "prompt_tokens": int(enc["input_ids"].shape[1]),
                "new_tokens": int(len(gen)), "hit_stop": hit_stop, "truncated": (not hit_stop) and len(gen) >= max_new_tokens}


def environment_versions() -> dict:
    import numpy
    import torch
    out = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda, "numpy": numpy.__version__,
           "hostname": platform.node()}
    for name in ("transformers", "peft", "tokenizers", "scipy", "safetensors", "accelerate"):
        try:
            out[name] = __import__(name).__version__
        except Exception:  # noqa: BLE001
            out[name] = None
    if torch.cuda.is_available():
        out["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return out
