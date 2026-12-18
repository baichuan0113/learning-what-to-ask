"""Job W-D -- LoRA SFT of a student LLM on a frozen word_sft_v1 teacher dataset (word plan D7; recipe = circuit Job D1 =
movie Job M-D, ported from stage2/movie/hpc_bundle_movie/training/train_sft.py).

    torchrun --standalone --nproc_per_node=2 training/train_sft.py \
        --config training/configs/elbo_eig_llama31_8b_lora_seed0.yaml

Nothing teacher-specific lives here: the config supplies the dataset paths.
Assistant-only loss via training/assistant_masking.py; no packing; no
inventory rebalancing; natural row order (shuffled by the Trainer's seeded
sampler).  Refuses to overwrite a completed run directory.

Differences from the movie file: docstring, word output tree, the schema comes from dataset.py (word_sft_v1, a variable
even number of messages), max_seq_length 2048 (from the config; 0 truncation asserted exactly as before), the base model
reference may be overridden with MTP_BASE_MODEL (a local checkpoint directory on another cluster).

2026-11-10 (rebuttal, second student backbone): the tokenizer goes through backbones.configure_tokenizer (config keys
chat_template / pad_token; Qwen3-8B uses the fixed non-thinking ChatML template), metrics.json records chat_template and the
tokenizer fingerprint, and the MTP_BASE_MODEL override is guarded (base_model_guard.py): the resolved reference is logged and
the run STOPs when MTP_BASE_MODEL differs from model_name_or_path unless MTP_ALLOW_BASE_MODEL_OVERRIDE=1 is exported.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)

from dataset import (IGNORE_INDEX, PadCollator, SFTDataset, assert_no_truncation,  # noqa: E402
                     length_stats, load_sft_rows, sha256_file, tokenize_rows)
from backbones import configure_tokenizer, describe as describe_tokenizer  # noqa: E402  (bundle root; 2026-11-10 second-backbone support)
from base_model_guard import checked_base_model_ref  # noqa: E402  (2026-11-10: guarded MTP_BASE_MODEL override)


def is_main() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def log(*a):
    if is_main():
        print(*a, flush=True)


def resolve(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(BUNDLE, path)


def load_config(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = os.path.abspath(path)
    return cfg


def verify_frozen(cfg: dict) -> dict:
    """Frozen checksums must verify (plan section 15.5 / 17); the train/val files must be in the list."""
    sha_file = resolve(cfg["frozen_sha256"])
    bad = []
    listed = set()
    n = 0
    with open(sha_file) as f:
        for line in f:
            digest, rel = line.strip().split("  ", 1)
            n += 1
            listed.add(rel)
            if sha256_file(os.path.join(BUNDLE, rel)) != digest:
                bad.append(rel)
    if bad:
        raise RuntimeError(f"frozen hash mismatch: {bad}")
    missing = [p for p in (cfg["train_file"], cfg["val_file"]) if p not in listed]
    if missing:
        raise RuntimeError(f"train/val files not covered by the frozen hash list: {missing}")
    man = json.load(open(resolve(cfg["frozen_manifest"])))
    return {"frozen_files_verified": n, "frozen_manifest_sha256": sha256_file(resolve(cfg["frozen_manifest"])),
            "prompt_template_sha256": man["prompt_template_sha256"],
            "train_file_sha256": sha256_file(resolve(cfg["train_file"])),
            "val_file_sha256": sha256_file(resolve(cfg["val_file"])),
            "master_trace_schema": man.get("master_trace_schema"), "sft_schema": man.get("sft_schema")}


def pick_attn_implementation(cfg: dict) -> str:
    want = cfg.get("attn_implementation", "auto")
    if want != "auto":
        return want
    try:
        import flash_attn  # noqa: F401
        return "flash_attention_2"
    except Exception:
        return "sdpa"


def environment_text() -> str:
    lines = [f"timestamp_utc: {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}",
             f"python: {sys.version.split()[0]} ({sys.executable})", f"platform: {platform.platform()}",
             f"torch: {torch.__version__} cuda: {torch.version.cuda} cudnn: {torch.backends.cudnn.version()}",
             f"cuda_available: {torch.cuda.is_available()} device_count: {torch.cuda.device_count()}"]
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        lines.append(f"gpu[{i}]: {p.name} {p.total_memory / 2**30:.0f} GiB cc{p.major}.{p.minor}")
    for k in ("SLURM_JOB_ID", "SLURM_JOB_NODELIST", "SLURM_CPUS_PER_TASK", "SLURM_JOB_PARTITION", "SLURM_JOB_ACCOUNT"):
        lines.append(f"{k}: {os.environ.get(k, '')}")
    try:
        lines.append("git_commit: " + subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=BUNDLE,
                                                                stderr=subprocess.DEVNULL).decode().strip())
    except Exception:
        lines.append("git_commit: (not a git repository)")
    try:
        frz = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], stderr=subprocess.DEVNULL).decode()
        lines.append("pip_freeze:\n" + frz)
    except Exception as e:
        lines.append(f"pip_freeze: unavailable ({e})")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", action="store_true", help="resume from the last checkpoint in output_dir (explicit human request only)")
    ap.add_argument("--max-train-rows", type=int, default=None, help="debug only")
    ap.add_argument("--tiny-debug", action="store_true", dest="tiny",
                    help="code-path smoke on an allocated node (NOT the login node: 4k-token logits over the 128k vocab): "
                         "random 2-layer Llama with the real tokenizer, 8 rows, 2 steps, tmp output dir")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    tr = cfg["training"]
    if args.tiny:
        import tempfile
        cfg["output_dir"] = tempfile.mkdtemp(prefix="tiny_debug_")
        cfg["expected_num_gpus"] = 1
        args.max_train_rows = args.max_train_rows or 8
        tr.update(per_device_train_batch_size=2, gradient_accumulation_steps=2, dataloader_num_workers=0,
                  bf16=False, tf32=False, logging_steps=1)
        cfg["gradient_checkpointing"] = False
        cfg["attn_implementation"] = "sdpa"
        cfg["optimizer"] = "adamw_torch"
        cfg["post_training"]["smoke_val_rows"] = 2

    from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed)
    from peft import LoraConfig, get_peft_model

    seed = int(cfg["training_seed"])
    set_seed(seed)                       # python / numpy / torch / cuda
    np.random.seed(seed)
    torch.manual_seed(seed)

    out_dir = resolve(cfg["output_dir"])
    if is_main():
        if os.path.exists(os.path.join(out_dir, "adapter_final")) or os.path.exists(os.path.join(out_dir, "metrics.json")):
            print(f"ERROR: {out_dir} already contains a completed run; refusing to overwrite", flush=True)
            sys.exit(4)
        if os.path.isdir(out_dir) and os.listdir(out_dir) and not args.resume:
            print(f"ERROR: {out_dir} exists and is non-empty; pass --resume only on explicit human request", flush=True)
            sys.exit(4)
        os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
        with open(os.path.join(out_dir, "config.yaml"), "w") as f:
            yaml.safe_dump({k: v for k, v in cfg.items() if not k.startswith("_")}, f, sort_keys=False)
        with open(os.path.join(out_dir, "environment.txt"), "w") as f:
            f.write(environment_text())

    # ---- safeguards (circuit plan section 31; movie hard rule 4) ----
    assert cfg["teacher"] in cfg["train_file"] and cfg["teacher"] in cfg["val_file"], "teacher/dataset path mismatch"
    assert "official" not in cfg["train_file"] and "official" not in cfg["val_file"]
    assert cfg["inventory_rebalancing"] is False and cfg["packing"] is False
    frozen = verify_frozen(cfg)
    log(f"frozen set verified: {frozen['frozen_files_verified']} files; prompt hash {frozen['prompt_template_sha256'][:16]}...")
    world_env = int(os.environ.get("WORLD_SIZE", "1"))
    if torch.cuda.is_available():
        assert torch.cuda.is_bf16_supported(), "bf16 unsupported on this GPU"
        if not os.environ.get("ALLOW_ANY_GPU_COUNT"):
            assert world_env == int(cfg["expected_num_gpus"]), \
                f"expected {cfg['expected_num_gpus']} training processes/GPUs, got WORLD_SIZE={world_env}"
    torch.backends.cuda.matmul.allow_tf32 = bool(tr.get("tf32", True))
    torch.backends.cudnn.allow_tf32 = bool(tr.get("tf32", True))

    # ---- tokenizer + data ----
    model_ref = checked_base_model_ref(cfg["model_name_or_path"], log=log)   # logs the resolved reference; STOPs on an unapproved MTP_BASE_MODEL swap
    tok = AutoTokenizer.from_pretrained(model_ref, local_files_only=cfg.get("local_files_only", True))
    configure_tokenizer(tok, cfg.get("chat_template", "model_default"), cfg["pad_token"], padding_side="right")   # asserts pad != eos
    log(f"tokenizer: chat_template={cfg.get('chat_template', 'model_default')} {describe_tokenizer(tok)}")
    train_rows = load_sft_rows(resolve(cfg["train_file"]))
    val_rows = load_sft_rows(resolve(cfg["val_file"]))
    assert len(train_rows) == cfg["expected_train_rows"], (len(train_rows), cfg["expected_train_rows"])
    assert len(val_rows) == cfg["expected_val_rows"], (len(val_rows), cfg["expected_val_rows"])
    assert all(r["prompt_template_sha256"] == frozen["prompt_template_sha256"] for r in train_rows + val_rows), \
        "SFT rows were compiled with a prompt template other than the frozen one"
    if args.max_train_rows:
        train_rows = train_rows[: args.max_train_rows]
    train_feats = tokenize_rows(tok, train_rows, "tokenize train", cfg["supervise_eot"], show_progress=is_main())
    val_feats = tokenize_rows(tok, val_rows if not args.tiny else val_rows[:4], "tokenize val", cfg["supervise_eot"], show_progress=is_main())
    st_train, st_val = length_stats(train_feats), length_stats(val_feats)
    assert_no_truncation(st_train, cfg["max_seq_length"], "train")
    assert_no_truncation(st_val, cfg["max_seq_length"], "val")
    log(f"train {st_train} \nval {st_val}")
    from assistant_masking import check_mask, build_input_and_labels
    for r in val_rows[:3]:
        chk = check_mask(tok, r["messages"], build_input_and_labels(tok, r["messages"], cfg["supervise_eot"]))
        assert all(chk.values()), chk

    # ---- model + LoRA ----
    attn = pick_attn_implementation(cfg)
    if args.tiny:
        from transformers import AutoConfig
        mc = AutoConfig.from_pretrained(model_ref, local_files_only=True)
        mc.update(dict(num_hidden_layers=2, hidden_size=64, intermediate_size=128, num_attention_heads=4,
                       num_key_value_heads=2, head_dim=16))
        mc._attn_implementation = "sdpa"
        model = AutoModelForCausalLM.from_config(mc, dtype=torch.float32)
        log("TINY DEBUG: random 2-layer model (code-path smoke only)")
    else:
        log(f"loading {model_ref} bf16, attn_implementation={attn}")
        model = AutoModelForCausalLM.from_pretrained(
            model_ref, dtype=torch.bfloat16, attn_implementation=attn,
            local_files_only=cfg.get("local_files_only", True))
    model.config.use_cache = False
    if cfg["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    lo = cfg["lora"]
    names = {n.split(".")[-1] for n, _ in model.named_modules()}
    missing = [t for t in lo["target_modules"] if t not in names]
    assert not missing, f"LoRA target modules not found in model: {missing}"
    total_params = sum(p.numel() for p in model.parameters())
    model = get_peft_model(model, LoraConfig(r=lo["r"], lora_alpha=lo["alpha"], lora_dropout=lo["dropout"],
                                             bias=lo["bias"], target_modules=list(lo["target_modules"]),
                                             task_type="CAUSAL_LM"))
    lora_layers = sum(1 for n, _ in model.named_modules() if n.endswith("lora_A"))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"total parameters: {total_params:,} | trainable (LoRA): {trainable:,} "
        f"({100 * trainable / total_params:.3f}%) | LoRA-wrapped modules: {lora_layers}")
    assert lora_layers == len(lo["target_modules"]) * model.config.num_hidden_layers, "unexpected LoRA module count"

    # ---- trainer ----
    targs = TrainingArguments(
        output_dir=os.path.join(out_dir, "checkpoints"),
        seed=seed, data_seed=int(cfg["data_seed"]),
        num_train_epochs=tr["num_train_epochs"], max_steps=2 if args.tiny else -1, learning_rate=tr["learning_rate"],
        weight_decay=tr["weight_decay"], lr_scheduler_type=tr["lr_scheduler_type"],
        warmup_ratio=tr["warmup_ratio"], per_device_train_batch_size=tr["per_device_train_batch_size"],
        per_device_eval_batch_size=tr["per_device_eval_batch_size"],
        gradient_accumulation_steps=tr["gradient_accumulation_steps"], max_grad_norm=tr["max_grad_norm"],
        logging_steps=tr["logging_steps"], eval_strategy=tr["eval_strategy"], save_strategy=tr["save_strategy"],
        save_total_limit=tr["save_total_limit"], load_best_model_at_end=tr["load_best_model_at_end"],
        metric_for_best_model=tr["metric_for_best_model"], greater_is_better=tr["greater_is_better"],
        dataloader_num_workers=tr["dataloader_num_workers"], bf16=tr["bf16"], fp16=tr["fp16"], tf32=tr["tf32"],
        optim=cfg["optimizer"], gradient_checkpointing=False,           # enabled manually above
        report_to=["none"], logging_dir=os.path.join(out_dir, "logs"), disable_tqdm=False,
        remove_unused_columns=False, label_names=["labels"], ddp_find_unused_parameters=False,
        group_by_length=False, save_only_model=False, log_level="info" if is_main() else "warning",
    )
    trainer = Trainer(model=model, args=targs, train_dataset=SFTDataset(train_feats),
                      eval_dataset=SFTDataset(val_feats), data_collator=PadCollator(tok.pad_token_id))
    world = trainer.args.world_size
    global_bs = tr["per_device_train_batch_size"] * tr["gradient_accumulation_steps"] * world
    log(f"world_size={world} global batch={global_bs} dialogues/update; steps/epoch~{len(train_feats) // global_bs}")

    t0 = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    result = trainer.train(resume_from_checkpoint=True if args.resume else None)
    runtime = time.time() - t0
    eval_final = trainer.evaluate()

    if is_main():
        trainer.model.save_pretrained(os.path.join(out_dir, "adapter_final"))   # best model (load_best_model_at_end)
        tok.save_pretrained(os.path.join(out_dir, "tokenizer"))
        state = trainer.state
        metrics = {
            "experiment_name": cfg["experiment_name"], "teacher": cfg["teacher"],
            "base_model": cfg["model_name_or_path"], "base_model_ref": model_ref, "attn_implementation": attn,
            "chat_template": cfg.get("chat_template", "model_default"), "tokenizer": describe_tokenizer(tok),
            "training_seed": seed, "data_seed": int(cfg["data_seed"]),
            "world_size": world, "global_batch_size": global_bs, "max_seq_length": cfg["max_seq_length"],
            "train_rows": len(train_feats), "val_rows": len(val_feats),
            "train_length_stats": st_train, "val_length_stats": st_val,
            "total_parameters": total_params, "trainable_parameters": trainable,
            "trainable_percent": 100 * trainable / total_params, "lora": lo, "optimizer": cfg["optimizer"],
            "train_result": dict(result.metrics), "final_eval": eval_final,
            "best_metric": state.best_metric, "best_model_checkpoint": state.best_model_checkpoint,
            "global_steps": state.global_step, "log_history": state.log_history,
            "training_runtime_s": runtime,
            "max_gpu_memory_allocated_gib": (torch.cuda.max_memory_allocated() / 2**30) if torch.cuda.is_available() else None,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "frozen": frozen,
            "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        }
        with open(os.path.join(out_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=1)
        with open(os.path.join(out_dir, "frozen_input_hashes.json"), "w") as f:
            json.dump(frozen, f, indent=1)
        log(f"saved adapter_final + tokenizer + metrics.json to {out_dir} ({runtime / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
