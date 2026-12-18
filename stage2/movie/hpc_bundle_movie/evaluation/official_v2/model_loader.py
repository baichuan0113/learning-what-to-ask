"""Base / student loading + greedy generation (movie plan D9, section 18; copied from
circuit evaluation/model_loader.py, condition handling generalised to N students).

All conditions share ONE tokenizer object, ONE chat template, ONE decoding config, ONE dtype and ONE
attention implementation.  A student is the base model with its frozen LoRA adapter attached (never
merged, never modified).  Conditions come from the evaluation config: ``conditions`` lists them, ``base``
never carries an adapter, every other condition is declared under
``students: {<condition>: {adapter, training_report, training_tokenizer, display, teacher_source}}``.
"""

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

PAD_TOKEN = "<|finetune_right_pad_id|>"          # same as the Job D training recipe (plan section 17)


def resolve(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(BUNDLE, path)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


PROTOCOLS = ("v1", "v2", "s3", "c")   # s3 = the Stage-3 cross-task protocol (s3_protocol.py): foreign scratchpad tags stripped, v2 path, v1 prompt; c = Track C canonical envelope (c_protocol.py)


def is_base(cfg: dict, condition: str) -> bool:
    """A base-like condition = no adapter (not declared under students:); v2 allows several (e.g. base_v2)."""
    return condition not in (cfg.get("students") or {})


def conditions_of(cfg: dict) -> List[str]:
    conds = list(cfg["conditions"])
    assert conds and len(set(conds)) == len(conds), conds
    if cfg.get("require_base_first", True):                  # gate configs without a base condition set this to false
        assert is_base(cfg, conds[0]), "the first condition must be a base-like (no adapter) condition"
    protos = cfg.get("condition_protocols") or {}
    missing = [c for c in conds if c not in protos]
    assert not missing, f"conditions without a condition_protocols: entry: {missing}"
    bad = [c for c in conds if protos[c] not in PROTOCOLS]
    assert not bad, f"unknown protocol for {bad}"
    return conds


def protocol_of(cfg: dict, condition: str) -> str:
    return str(cfg["condition_protocols"][condition])


def prompt_dir_of(cfg: dict, condition: str) -> str:
    return resolve(cfg["prompt_dirs"][protocol_of(cfg, condition)])


def budgets_of(cfg: dict, condition: str) -> dict:
    b = cfg["decoding"]["budgets"][protocol_of(cfg, condition)]
    return {"question_max_new_tokens": int(b["question_max_new_tokens"]), "final_max_new_tokens": int(b["final_max_new_tokens"])}


def student_info(cfg: dict, condition: str) -> Optional[dict]:
    """{adapter, training_report, training_tokenizer, display, teacher_source} (resolved paths) for a student; None for base-like."""
    if is_base(cfg, condition):
        return None
    s = (cfg.get("students") or {})[condition]
    return {"adapter": resolve(s["adapter"]), "training_report": resolve(s["training_report"]),
            "training_tokenizer": resolve(s["training_tokenizer"]), "display": s.get("display", condition),
            "teacher_source": s.get("teacher_source", ""), "teacher": s.get("teacher", "")}


def adapter_path(cfg: dict, condition: str) -> Optional[str]:
    s = student_info(cfg, condition)
    return None if s is None else s["adapter"]


def display_of(cfg: dict, condition: str) -> str:
    if is_base(cfg, condition):
        return (cfg.get("base_displays") or {}).get(condition, cfg.get("base_display", "Base Llama-3.1-8B-Instruct"))
    return student_info(cfg, condition)["display"]


def teacher_source_of(cfg: dict, condition: str) -> str:
    return "none" if is_base(cfg, condition) else student_info(cfg, condition)["teacher_source"]


def load_tokenizer(cfg: dict):
    """2026-11-10: pad token and chat template come from cfg['decoding'] (defaults = the frozen Llama values), so a second
    backbone (Qwen3: pad <|endoftext|>, fixed ChatML non-thinking template) renders exactly as its students were trained."""
    from transformers import AutoTokenizer
    from backbones import configure_tokenizer  # bundle root
    d = cfg.get("decoding") or {}
    tok = AutoTokenizer.from_pretrained(cfg["base_model"], local_files_only=cfg.get("local_files_only", True))
    configure_tokenizer(tok, d.get("chat_template", "model_default"), d.get("pad_token", PAD_TOKEN), padding_side="left")
    return tok


def load_training_tokenizer(path: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path, local_files_only=True)


def tokenizer_fingerprint(tok) -> dict:
    """Hash of the vocabulary/merges + chat template, so 'same tokenizer' is checkable."""
    vocab = json.dumps(tok.get_vocab(), sort_keys=True).encode()
    return {"vocab_sha256": hashlib.sha256(vocab).hexdigest(),
            "chat_template_sha256": hashlib.sha256((tok.chat_template or "").encode()).hexdigest(),
            "eos_token": tok.eos_token, "eos_token_id": tok.eos_token_id,
            "pad_token": tok.pad_token, "pad_token_id": tok.pad_token_id, "vocab_size": len(tok)}


def same_tokenizer(fp_a: dict, fp_b: dict) -> bool:
    return fp_a["vocab_sha256"] == fp_b["vocab_sha256"] and fp_a["chat_template_sha256"] == fp_b["chat_template_sha256"]


def stop_token_ids(model, tok) -> List[int]:
    ids = {int(tok.eos_token_id)}
    g = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if g is not None:
        ids.update(int(x) for x in (g if isinstance(g, (list, tuple)) else [g]))
    return sorted(ids)


def load_model(cfg: dict, condition: str, device: str = "cuda"):
    """condition='base' -> plain Llama; any student -> base + its frozen adapter (never merged)."""
    import torch
    from transformers import AutoModelForCausalLM
    assert condition in conditions_of(cfg), condition
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[cfg["decoding"]["dtype"]]
    model = AutoModelForCausalLM.from_pretrained(
        cfg["base_model"], dtype=dtype, attn_implementation=cfg["decoding"]["attn_implementation"],
        local_files_only=cfg.get("local_files_only", True))
    adapter = adapter_path(cfg, condition)
    if not is_base(cfg, condition):
        assert adapter is not None, f"student condition {condition!r} must carry its frozen adapter"
        for fn in ("adapter_config.json", "adapter_model.safetensors"):
            if not os.path.exists(os.path.join(adapter, fn)):
                raise RuntimeError(f"STOP: adapter file missing for {condition}: {os.path.join(adapter, fn)}")
    if adapter is not None:                        # students only; base never enters this branch
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def has_adapter(model) -> bool:
    return any("lora" in n.lower() for n, _ in model.named_modules())


def generate_greedy(model, tok, messages: List[dict], max_new_tokens: int, stop_ids: List[int]) -> Dict[str, object]:
    """Render with the chat template (add_generation_prompt=True, as in training),
    greedy-decode, return the decoded continuation + token counts."""
    import torch
    with torch.no_grad():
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
