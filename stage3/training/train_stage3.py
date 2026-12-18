"""Stage-3 leave-one-task-out student: LoRA SFT of Llama-3.1-8B-Instruct on the frozen 1,800-row subsets of TWO source tasks
with the task-balanced paired objective (stage3 plan rev 2, sections 6-8; recipe = Stage-2 Job D1 / M-D / W-D).

    torchrun --standalone --nproc_per_node=2 stage3/training/train_stage3.py --config stage3/training/configs/movie_word_to_circuit.yaml

The config names the two sources (a, b) with their subset files + manifests and the frozen validation files; nothing of the
held-out task is read.  Refuses to overwrite a completed run directory.  Ported from stage2/word/hpc_bundle_word/training/
train_sft.py; differences: two sources, PairedDataset + BalancedTrainer, manifest-based frozen verification, per-task losses."""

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
STAGE3 = os.path.abspath(os.path.join(HERE, ".."))
for p in (HERE, STAGE3):
    if p not in sys.path:
        sys.path.insert(0, p)

from assistant_masking import build_input_and_labels, check_mask  # noqa: E402
from balanced_trainer import BalancedTrainer, PairingCallback  # noqa: E402
from dataset import (PadCollator, PairedDataset, PlainDataset, assert_no_truncation, length_stats, load_sft_rows,  # noqa: E402
                     sha256_file, tokenize_rows)

TASKS = ("circuit", "movie", "word")


def is_main() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def log(*a):
    if is_main():
        print(*a, flush=True)


def resolve(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(STAGE3, path)


def load_config(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = os.path.abspath(path)
    return cfg


def frozen_entry(list_path: str, rel: str) -> str:
    for line in open(list_path):
        parts = line.strip().split("  ", 1)
        if len(parts) == 2 and parts[1] == rel:
            return parts[0]
    raise RuntimeError(f"{rel} not in {list_path}")


def verify_canonical_source(name: str, s: dict, held_out: str) -> dict:
    """Track C: the canonical subset / val file equal their manifest; the manifest chains to the Track N subset manifest (whose
    subset and frozen Stage-2 source still verify) and to the frozen val file; the prompt hash is the canonical template hash."""
    assert s["task"] in TASKS and s["task"] != held_out, (s["task"], held_out)
    man = json.load(open(resolve(s["subset_manifest"])))
    if not man.get("canonical") or man["task"] != s["task"]:
        raise RuntimeError(f"source {name}: not a canonical manifest for {s['task']}")
    sub = resolve(s["train_file"])
    if man["subset_file"] != sub or sha256_file(sub) != man["subset_sha256"]:
        raise RuntimeError(f"source {name}: canonical subset file != manifest")
    if sha256_file(man["canonical_of"]) != man["canonical_of_sha256"]:
        raise RuntimeError(f"source {name}: the Track N manifest changed since canonicalisation")
    base = json.load(open(man["canonical_of"]))
    if base["task"] != s["task"] or sha256_file(base["subset_file"]) != base["subset_sha256"] or base["subset_sha256"] != man["source_subset_sha256"]:
        raise RuntimeError(f"source {name}: the Track N subset no longer matches its manifest / the canonical manifest")
    src_sha = sha256_file(base["source_train_file"])
    if src_sha != base["source_train_sha256"] or src_sha != frozen_entry(base["source_frozen_list"], s["source_frozen_rel"]):
        raise RuntimeError(f"source {name}: the Stage-2 source train file no longer matches its frozen list")
    val = resolve(s["val_file"])
    if val != man["val_file"] or sha256_file(val) != man["val_sha256"]:
        raise RuntimeError(f"source {name}: canonical validation file != manifest")
    if sha256_file(man["source_val_file"]) != man["source_val_sha256"] or man["source_val_sha256"] != base["source_val_sha256"]:
        raise RuntimeError(f"source {name}: the frozen Stage-2 val file changed")
    if s["prompt_template_sha256"] != man["prompt_template_sha256"]:
        raise RuntimeError(f"source {name}: config prompt hash != the canonical prompt template hash of the manifest")
    for marker in ("official", held_out):
        assert marker not in os.path.basename(sub) and marker not in os.path.basename(val), (marker, sub, val)
    return {"task": s["task"], "canonical": True, "subset_file": sub, "subset_sha256": man["subset_sha256"], "n_subset": man["n"], "selection_rule": man["selection_rule"],
            "canonical_of": man["canonical_of"], "source_subset_sha256": man["source_subset_sha256"], "source_train_file": base["source_train_file"],
            "source_train_sha256": src_sha, "val_file": val, "val_sha256": man["val_sha256"], "source_val_sha256": man["source_val_sha256"],
            "prompt_template_sha256": s["prompt_template_sha256"], "source_prompt_template_sha256": man["source_prompt_template_sha256"],
            "wrapper_sha256": man["wrapper_sha256"], "round_trip": man["round_trip"]}


def verify_source(name: str, s: dict, held_out: str, canonical: bool = False) -> dict:
    if canonical:
        return verify_canonical_source(name, s, held_out)
    """The subset file equals its manifest (sha256, n, ids); the manifest's source file equals the bundle's frozen-list entry;
    the validation file equals the manifest's recorded hash; the source task is not the held-out task."""
    assert s["task"] in TASKS and s["task"] != held_out, (s["task"], held_out)
    man = json.load(open(resolve(s["subset_manifest"])))
    sub = resolve(s["train_file"])
    if man["task"] != s["task"] or man["subset_file"] != sub:
        raise RuntimeError(f"source {name}: manifest/task/subset mismatch")
    if sha256_file(sub) != man["subset_sha256"]:
        raise RuntimeError(f"source {name}: subset file hash != manifest")
    src_sha = sha256_file(man["source_train_file"])
    if src_sha != man["source_train_sha256"] or src_sha != frozen_entry(man["source_frozen_list"], s["source_frozen_rel"]):
        raise RuntimeError(f"source {name}: the Stage-2 source train file no longer matches its frozen list")
    val = resolve(s["val_file"])
    if val != man["source_val_file"] or sha256_file(val) != man["source_val_sha256"]:
        raise RuntimeError(f"source {name}: validation file != the manifest's recorded frozen val file")
    for marker in ("official", held_out):
        assert marker not in os.path.basename(sub) and marker not in os.path.basename(val), (marker, sub, val)
    return {"task": s["task"], "subset_file": sub, "subset_sha256": man["subset_sha256"], "n_subset": man["n"], "selection_rule": man["selection_rule"],
            "source_train_file": man["source_train_file"], "source_train_sha256": src_sha, "val_file": val, "val_sha256": man["source_val_sha256"],
            "prompt_template_sha256": s["prompt_template_sha256"]}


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
        frz = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], stderr=subprocess.DEVNULL).decode()
        lines.append("pip_freeze:\n" + frz)
    except Exception as e:  # noqa: BLE001
        lines.append(f"pip_freeze: unavailable ({e})")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", action="store_true", help="resume from the last checkpoint in output_dir (explicit human request only)")
    ap.add_argument("--max-train-rows", type=int, default=None, help="debug only: first N pairs")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    tr = cfg["training"]
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, set_seed
    from peft import LoraConfig, get_peft_model

    seed = int(cfg["training_seed"])
    set_seed(seed)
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

    # ---- safeguards + frozen verification ----
    held_out = cfg["held_out_task"]
    assert held_out in TASKS
    assert cfg["packing"] is False and cfg["method"] == "lora"
    canonical = bool(cfg.get("canonical", False))
    srcs = {k: verify_source(k, cfg["sources"][k], held_out, canonical) for k in ("a", "b")}
    assert srcs["a"]["task"] != srcs["b"]["task"] and {srcs["a"]["task"], srcs["b"]["task"], held_out} == set(TASKS)
    log(f"sources verified: a={srcs['a']['task']} ({srcs['a']['n_subset']} rows), b={srcs['b']['task']} ({srcs['b']['n_subset']} rows); held out {held_out}"
        + ("; TRACK C canonical envelope data" if canonical else ""))
    world_env = int(os.environ.get("WORLD_SIZE", "1"))
    if torch.cuda.is_available():
        assert torch.cuda.is_bf16_supported(), "bf16 unsupported on this GPU"
        if not os.environ.get("ALLOW_ANY_GPU_COUNT"):
            assert world_env == int(cfg["expected_num_gpus"]), f"expected {cfg['expected_num_gpus']} training processes/GPUs, got WORLD_SIZE={world_env}"
    torch.backends.cuda.matmul.allow_tf32 = bool(tr.get("tf32", True))
    torch.backends.cudnn.allow_tf32 = bool(tr.get("tf32", True))

    # ---- tokenizer + data ----
    model_ref = os.environ.get("MTP_BASE_MODEL", "").strip() or cfg["model_name_or_path"]
    log(f"base model reference: {model_ref}")
    tok = AutoTokenizer.from_pretrained(model_ref, local_files_only=cfg.get("local_files_only", True))
    tok.pad_token = cfg["pad_token"]
    tok.padding_side = "right"
    assert tok.pad_token_id is not None and tok.pad_token_id != tok.eos_token_id
    feats, stats = {}, {}
    for k in ("a", "b"):
        s, task = srcs[k], srcs[k]["task"]
        train_rows = load_sft_rows(s["subset_file"], task, canonical)
        val_rows = load_sft_rows(s["val_file"], task, canonical)
        assert len(train_rows) == int(cfg["sources"][k]["expected_train_rows"]) == s["n_subset"], (len(train_rows), s["n_subset"])
        assert len(val_rows) == int(cfg["sources"][k]["expected_val_rows"]), len(val_rows)
        assert all(r["prompt_template_sha256"] == s["prompt_template_sha256"] for r in train_rows + val_rows), f"{task}: prompt hash of the rows != config"
        if args.max_train_rows:
            train_rows = train_rows[: args.max_train_rows]
        feats[k] = {"train": tokenize_rows(tok, train_rows, task, f"tokenize {task} train", cfg["supervise_eot"], is_main()),
                    "val": tokenize_rows(tok, val_rows, task, f"tokenize {task} val", cfg["supervise_eot"], is_main())}
        stats[k] = {"train": length_stats(feats[k]["train"]), "val": length_stats(feats[k]["val"])}
        assert_no_truncation(stats[k]["train"], cfg["max_seq_length"], f"{task} train")
        assert_no_truncation(stats[k]["val"], cfg["max_seq_length"], f"{task} val")
        for r in val_rows[:3]:
            chk = check_mask(tok, r["messages"], build_input_and_labels(tok, r["messages"], cfg["supervise_eot"]))
            assert all(chk.values()), (task, chk)
        log(f"{task}: train {stats[k]['train']}\n{task}: val {stats[k]['val']}")

    # ---- model + LoRA ----
    attn = pick_attn_implementation(cfg)
    log(f"loading {model_ref} bf16, attn_implementation={attn}")
    model = AutoModelForCausalLM.from_pretrained(model_ref, dtype=torch.bfloat16, attn_implementation=attn, local_files_only=cfg.get("local_files_only", True))
    model.config.use_cache = False
    if cfg["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    lo = cfg["lora"]
    names = {n.split(".")[-1] for n, _ in model.named_modules()}
    missing = [t for t in lo["target_modules"] if t not in names]
    assert not missing, f"LoRA target modules not found in model: {missing}"
    total_params = sum(p.numel() for p in model.parameters())
    model = get_peft_model(model, LoraConfig(r=lo["r"], lora_alpha=lo["alpha"], lora_dropout=lo["dropout"], bias=lo["bias"],
                                             target_modules=list(lo["target_modules"]), task_type="CAUSAL_LM"))
    lora_layers = sum(1 for n, _ in model.named_modules() if n.endswith("lora_A"))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"total parameters: {total_params:,} | trainable (LoRA): {trainable:,} ({100 * trainable / total_params:.3f}%) | LoRA-wrapped modules: {lora_layers}")
    assert lora_layers == len(lo["target_modules"]) * model.config.num_hidden_layers, "unexpected LoRA module count"

    # ---- trainer ----
    targs = TrainingArguments(
        output_dir=os.path.join(out_dir, "checkpoints"), seed=seed, data_seed=int(cfg["data_seed"]),
        num_train_epochs=tr["num_train_epochs"], learning_rate=tr["learning_rate"], weight_decay=tr["weight_decay"],
        lr_scheduler_type=tr["lr_scheduler_type"], warmup_ratio=tr["warmup_ratio"],
        per_device_train_batch_size=tr["per_device_train_batch_size"], per_device_eval_batch_size=tr["per_device_eval_batch_size"],
        gradient_accumulation_steps=tr["gradient_accumulation_steps"], max_grad_norm=tr["max_grad_norm"],
        logging_steps=tr["logging_steps"], eval_strategy=tr["eval_strategy"], save_strategy=tr["save_strategy"],
        save_total_limit=tr["save_total_limit"], load_best_model_at_end=tr["load_best_model_at_end"],
        metric_for_best_model=tr["metric_for_best_model"], greater_is_better=tr["greater_is_better"],
        dataloader_num_workers=tr["dataloader_num_workers"], bf16=tr["bf16"], fp16=tr["fp16"], tf32=tr["tf32"],
        optim=cfg["optimizer"], gradient_checkpointing=False, report_to=["none"], logging_dir=os.path.join(out_dir, "logs"),
        disable_tqdm=False, remove_unused_columns=False, label_names=["labels"], ddp_find_unused_parameters=False,
        group_by_length=False, save_only_model=False, log_level="info" if is_main() else "warning")
    train_ds = PairedDataset(feats["a"]["train"], feats["b"]["train"], int(cfg["data_seed"]))
    eval_sets = {"a": PlainDataset(feats["a"]["val"]), "b": PlainDataset(feats["b"]["val"])}
    w = cfg["balanced_loss"]["task_weights"]
    trainer = BalancedTrainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=eval_sets["a"],
                              data_collator=PadCollator(tok.pad_token_id), eval_sets=eval_sets, task_weights=(w["a"], w["b"]),
                              callbacks=[PairingCallback(train_ds)])
    world = trainer.args.world_size
    pairs_per_update = tr["per_device_train_batch_size"] * tr["gradient_accumulation_steps"] * world
    log(f"world_size={world} pairs/update={pairs_per_update} (= {2 * pairs_per_update} dialogues); updates/epoch~{len(train_ds) // pairs_per_update}")

    t0 = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    result = trainer.train(resume_from_checkpoint=True if args.resume else None)
    runtime = time.time() - t0
    eval_final = trainer.evaluate()

    if is_main():
        trainer.model.save_pretrained(os.path.join(out_dir, "adapter_final"))
        tok.save_pretrained(os.path.join(out_dir, "tokenizer"))
        state = trainer.state
        metrics = {"experiment_name": cfg["experiment_name"], "run": cfg["run"], "held_out_task": held_out,
                   "sources": {k: {"task": srcs[k]["task"], "n_train": len(feats[k]["train"]), "n_val": len(feats[k]["val"]),
                                   "train_length_stats": stats[k]["train"], "val_length_stats": stats[k]["val"], "subset_sha256": srcs[k]["subset_sha256"]} for k in ("a", "b")},
                   "task_weights": w, "canonical": canonical, "track": ("C" if canonical else "N"), "base_model": cfg["model_name_or_path"], "base_model_ref": model_ref, "attn_implementation": attn,
                   "training_seed": seed, "data_seed": int(cfg["data_seed"]), "world_size": world, "pairs_per_update": pairs_per_update,
                   "dialogues_per_update": 2 * pairs_per_update, "max_seq_length": cfg["max_seq_length"],
                   "total_parameters": total_params, "trainable_parameters": trainable, "trainable_percent": 100 * trainable / total_params,
                   "lora": lo, "optimizer": cfg["optimizer"], "train_result": dict(result.metrics), "final_eval": eval_final,
                   "best_metric": state.best_metric, "best_model_checkpoint": state.best_model_checkpoint, "global_steps": state.global_step,
                   "log_history": state.log_history, "training_runtime_s": runtime,
                   "max_gpu_memory_allocated_gib": (torch.cuda.max_memory_allocated() / 2**30) if torch.cuda.is_available() else None,
                   "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "frozen": srcs,
                   "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
        with open(os.path.join(out_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=1)
        with open(os.path.join(out_dir, "frozen_input_hashes.json"), "w") as f:
            json.dump(srcs, f, indent=1)
        log(f"saved adapter_final + tokenizer + metrics.json to {out_dir} ({runtime / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
