"""Recover a training run whose torchrun process died AFTER the last epoch (e.g. Slurm 529285: CUDA OOM inside
Trainer._load_best_model on rank 1 while loading the best adapter onto GPU 0, a PEFT/safetensors device quirk) but whose
best checkpoint is on disk.  Produces exactly what train_sft.py would have saved for the best model: adapter_final/
(the best checkpoint's adapter files, byte-identical), tokenizer/, metrics.json (from trainer_state.json; fields that
only the live process knew are marked), frozen_input_hashes.json.  CPU only; run post_train_checks.py + write_training_report.py afterwards.

    python training/finalize_from_checkpoint.py --config <yaml> [--checkpoint <dir>]
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)
from dataset import length_stats, load_sft_rows, sha256_file, tokenize_rows  # noqa: E402
from train_sft import load_config, resolve, verify_frozen  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", default=None, help="default: best_model_checkpoint of the newest checkpoint's trainer_state.json")
    ap.add_argument("--slurm-log", default=None, dest="slurm_log", help="the failed job's .out log (training runtime + eval lines)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    out = resolve(cfg["output_dir"])
    if os.path.exists(os.path.join(out, "adapter_final")) or os.path.exists(os.path.join(out, "metrics.json")):
        raise SystemExit(f"STOP: {out} already finalized")
    ckpts = sorted((d for d in os.listdir(os.path.join(out, "checkpoints")) if d.startswith("checkpoint-")), key=lambda d: int(d.split("-")[1]))
    newest = os.path.join(out, "checkpoints", ckpts[-1])
    state = json.load(open(os.path.join(newest, "trainer_state.json")))
    best = args.checkpoint or state["best_model_checkpoint"]
    assert os.path.exists(os.path.join(best, "adapter_model.safetensors")), best
    bstate = json.load(open(os.path.join(best, "trainer_state.json")))
    print(f"newest {newest} (step {state['global_step']}); best {best} (eval {state['best_metric']})")
    # adapter_final = the best checkpoint's adapter (what Trainer would have reloaded and save_pretrained would have written)
    os.makedirs(os.path.join(out, "adapter_final"), exist_ok=True)
    for fn in ("adapter_model.safetensors", "adapter_config.json", "README.md"):
        if os.path.exists(os.path.join(best, fn)):
            shutil.copy2(os.path.join(best, fn), os.path.join(out, "adapter_final", fn))
    from transformers import AutoTokenizer
    from backbones import configure_tokenizer, describe as describe_tokenizer  # bundle root; 2026-11-10: same template/pad as train_sft.py
    tok = AutoTokenizer.from_pretrained(cfg["model_name_or_path"], local_files_only=cfg.get("local_files_only", True))
    configure_tokenizer(tok, cfg.get("chat_template", "model_default"), cfg["pad_token"], padding_side="right")
    tok.save_pretrained(os.path.join(out, "tokenizer"))
    frozen = verify_frozen(cfg)
    train_rows, val_rows = load_sft_rows(resolve(cfg["train_file"])), load_sft_rows(resolve(cfg["val_file"]))
    st_train = length_stats(tokenize_rows(tok, train_rows, "tokenize train", cfg["supervise_eot"], show_progress=False))
    st_val = length_stats(tokenize_rows(tok, val_rows, "tokenize val", cfg["supervise_eot"], show_progress=False))
    tr = cfg["training"]
    world = int(cfg["expected_num_gpus"])
    runtime = None
    if args.slurm_log and os.path.exists(args.slurm_log):
        m = re.findall(r"675/675 \[(\d+):(\d+):(\d+)<", open(args.slurm_log, errors="ignore").read())
        if m:
            h, mi, s = m[-1]
            runtime = int(h) * 3600 + int(mi) * 60 + int(s)
    evals = [h for h in state["log_history"] if "eval_loss" in h]
    metrics = {"experiment_name": cfg["experiment_name"], "teacher": cfg["teacher"], "base_model": cfg["model_name_or_path"],
               "attn_implementation": "sdpa (assumed; not recorded by the dead process)", "training_seed": int(cfg["training_seed"]),
               "data_seed": int(cfg["data_seed"]), "world_size": world,
               "global_batch_size": tr["per_device_train_batch_size"] * tr["gradient_accumulation_steps"] * world, "max_seq_length": cfg["max_seq_length"],
               "train_rows": len(train_rows), "val_rows": len(val_rows), "train_length_stats": st_train, "val_length_stats": st_val,
               "total_parameters": None, "trainable_parameters": None, "trainable_percent": None, "lora": cfg["lora"], "optimizer": cfg["optimizer"],
               "train_result": {"note": "process died after the last epoch (see recovery_note)", "train_loss_last": next((h["loss"] for h in reversed(state["log_history"]) if "loss" in h), None)},
               "final_eval": evals[-1] if evals else None, "best_metric": state["best_metric"], "best_model_checkpoint": state["best_model_checkpoint"],
               "global_steps": state["global_step"], "log_history": state["log_history"], "training_runtime_s": runtime,
               "max_gpu_memory_allocated_gib": None, "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "frozen": frozen,
               "chat_template": cfg.get("chat_template", "model_default"), "tokenizer": describe_tokenizer(tok),
               "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
               "recovery_note": f"finalized by training/finalize_from_checkpoint.py from {os.path.basename(best)} after the torchrun process failed in "
                                f"Trainer._load_best_model (CUDA OOM on rank 1 loading the adapter onto GPU 0); adapter weights = that checkpoint, byte-identical",
               "best_checkpoint_trainer_state_step": bstate["global_step"]}
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)
    with open(os.path.join(out, "frozen_input_hashes.json"), "w") as f:
        json.dump(frozen, f, indent=1)
    print(f"finalized {out}: adapter_final from {best}, best eval {state['best_metric']:.4f}, runtime {runtime}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
