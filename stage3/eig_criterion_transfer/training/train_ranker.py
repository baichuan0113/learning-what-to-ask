"""Stage 3b ranker training: LoRA on Llama-3.1-8B-Instruct with the 8-way ranking loss over the candidate-letter logits, on
task-balanced pairs of the two source tasks (0.5 L_A + 0.5 L_B per microbatch), Stage-2 recipe (plan sections 12-14).

    torchrun --standalone --nproc_per_node=2 training/train_ranker.py --config configs/train/MW_to_C_soft.yaml

The held-out task is never read.  Refuses to overwrite a completed run."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import sys
import time

import numpy as np
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
STAGE3B = os.path.abspath(os.path.join(HERE, ".."))
for p in (HERE, os.path.join(STAGE3B, "build")):
    if p not in sys.path:
        sys.path.insert(0, p)
from loss import candidate_logits, ranking_loss  # noqa: E402
from ranking_data import (PAD_TOKEN, PairedRankingDataset, PlainRankingDataset, RankingCollator, candidate_token_ids, length_stats,  # noqa: E402
                          load_examples, sha256_file, tokenize_examples)
from s3b_common import K, prompt_template_sha256  # noqa: E402

TASKS = ("circuit", "movie", "word")
CONDITIONS = ("soft", "hard", "shuffled", "teacher")


def is_main() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def log(*a):
    if is_main():
        print(*a, flush=True)


def resolve(p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(STAGE3B, p)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--max-train-rows", type=int, default=None, dest="max_rows", help="debug: first N examples per source")
    ap.add_argument("--output-dir", default=None, dest="output_dir", help="smoke only: override output_dir")
    ap.add_argument("--epochs", type=float, default=None, help="smoke only: override num_train_epochs")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    if args.epochs:
        cfg["training"]["num_train_epochs"] = args.epochs
    tr = cfg["training"]
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments, set_seed
    from peft import LoraConfig, get_peft_model

    seed = int(cfg["training_seed"])
    set_seed(seed)
    cond = cfg["condition"]
    assert cond in CONDITIONS, cond
    held_out = cfg["held_out_task"]
    out_dir = resolve(cfg["output_dir"])
    if is_main():
        if os.path.exists(os.path.join(out_dir, "adapter_final")) or os.path.exists(os.path.join(out_dir, "metrics.json")):
            print(f"ERROR: {out_dir} already contains a completed run; refusing to overwrite", flush=True)
            sys.exit(4)
        os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
        with open(os.path.join(out_dir, "config.yaml"), "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
    model_ref = os.environ.get("MTP_BASE_MODEL", "").strip() or cfg["model_name_or_path"]
    tok = AutoTokenizer.from_pretrained(model_ref, local_files_only=True)
    tok.pad_token = PAD_TOKEN
    tok.padding_side = "right"
    cand_ids = candidate_token_ids(tok)
    log(f"candidate token ids: {dict(zip('ABCDEFGH', cand_ids))}")

    # ---- data (two sources; the held-out task is never read) ----
    feats, stats, frozen = {}, {}, {}
    for k in ("a", "b"):
        s = cfg["sources"][k]
        task = s["task"]
        assert task in TASKS and task != held_out, (task, held_out)
        for path in (s["train"], s["val"]):
            assert held_out not in os.path.basename(resolve(path)) and "official" not in os.path.basename(resolve(path)), path
        train_rows = load_examples(resolve(s["train"]), cfg.get("drop_low_contrast", True))
        val_rows = load_examples(resolve(s["val"]), cfg.get("drop_low_contrast", True))
        if args.max_rows:
            train_rows, val_rows = train_rows[: args.max_rows], val_rows[: max(8, args.max_rows // 8)]
        if cond == "teacher":
            assert all(r.get("teacher_action_id") is not None for r in train_rows + val_rows), f"{task}: the teacher condition needs the *_teacher.jsonl variant"
        feats[k] = {"train": tokenize_examples(tok, train_rows, cond, seed, task), "val": tokenize_examples(tok, val_rows, cond, seed, task)}
        stats[k] = {"train": length_stats(feats[k]["train"]), "val": length_stats(feats[k]["val"])}
        for split in ("train", "val"):
            if stats[k][split]["max"] > int(cfg["max_seq_length"]):
                raise RuntimeError(f"{task} {split}: longest prompt {stats[k][split]['max']} > max_seq_length {cfg['max_seq_length']} (raise it; no truncation)")
        frozen[k] = {"task": task, "train_file": resolve(s["train"]), "train_sha256": sha256_file(resolve(s["train"])), "val_file": resolve(s["val"]),
                     "val_sha256": sha256_file(resolve(s["val"])), "n_train": len(feats[k]["train"]), "n_val": len(feats[k]["val"]), "condition": cond}
        log(f"{task}: train {stats[k]['train']} | val {stats[k]['val']}")

    # ---- model + LoRA ----
    attn = cfg.get("attn_implementation", "sdpa")
    model = AutoModelForCausalLM.from_pretrained(model_ref, dtype=torch.bfloat16, attn_implementation=attn, local_files_only=True)
    model.config.use_cache = False
    if cfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    lo = cfg["lora"]
    model = get_peft_model(model, LoraConfig(r=lo["r"], lora_alpha=lo["alpha"], lora_dropout=lo["dropout"], bias=lo["bias"],
                                             target_modules=list(lo["target_modules"]), task_type="CAUSAL_LM"))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log(f"trainable {trainable:,} / {total:,} ({100 * trainable / total:.3f}%)")

    class RankingTrainer(Trainer):
        def __init__(self, *a, eval_sets=None, weights=(0.5, 0.5), **kw):
            super().__init__(*a, **kw)
            self.eval_sets = eval_sets or {}
            self.weights = weights
            self.model_accepts_loss_kwargs = False

        def _part_loss(self, model, part):
            out = model(input_ids=part["input_ids"], attention_mask=part["attention_mask"])
            z = candidate_logits(out.logits, part["last_index"], cand_ids)
            return ranking_loss(z, part, cond), z

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            if "a" in inputs:
                la, _ = self._part_loss(model, inputs["a"])
                lb, _ = self._part_loss(model, inputs["b"])
                loss = self.weights[0] * la + self.weights[1] * lb
                if self.state.global_step % max(1, self.args.logging_steps) == 0 and torch.is_grad_enabled():
                    self._last_parts = (float(la.detach()), float(lb.detach()))
                return (loss, None) if return_outputs else loss
            loss, _ = self._part_loss(model, inputs)
            return (loss, None) if return_outputs else loss

        def log(self, logs, *a, **kw):
            parts = getattr(self, "_last_parts", None)
            if parts and "loss" in logs:
                logs["loss_a"], logs["loss_b"] = parts
            super().log(logs, *a, **kw)

        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
            model = self.model
            model.eval()
            res = {}
            for name, ds in self.eval_sets.items():
                dl = self.get_eval_dataloader(ds)
                tot, n, top1, choices = 0.0, 0, 0, np.zeros(K)
                with torch.no_grad():
                    for batch in dl:
                        batch = self._prepare_inputs(batch)
                        loss, z = self._part_loss(model, batch)
                        tot += float(loss) * batch["input_ids"].shape[0]
                        n += batch["input_ids"].shape[0]
                        ch = z.argmax(-1)
                        top1 += int((ch == batch["hard"]).sum())
                        for c in ch.tolist():
                            choices[c] += 1
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    t = torch.tensor([tot, n, top1], device=self.args.device)
                    torch.distributed.all_reduce(t)
                    tot, n, top1 = float(t[0]), int(t[1]), int(t[2])
                res[f"{metric_key_prefix}_{name}_loss"] = tot / max(1, n)
                res[f"{metric_key_prefix}_{name}_hard_top1"] = top1 / max(1, n)
                res[f"{metric_key_prefix}_{name}_choice_max_share"] = float(choices.max() / max(1, choices.sum()))
            res[f"{metric_key_prefix}_loss"] = self.weights[0] * res[f"{metric_key_prefix}_a_loss"] + self.weights[1] * res[f"{metric_key_prefix}_b_loss"]
            res["epoch"] = self.state.epoch
            self.log(res)
            self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, res)
            model.train()
            return res

    class PairingCallback(TrainerCallback):
        def __init__(self, ds):
            self.ds = ds

        def on_epoch_begin(self, args, state, control, **kw):
            self.ds.set_epoch(int(state.epoch or 0))

    targs = TrainingArguments(
        output_dir=os.path.join(out_dir, "checkpoints"), seed=seed, data_seed=int(cfg["data_seed"]),
        num_train_epochs=tr["num_train_epochs"], learning_rate=tr["learning_rate"], weight_decay=tr["weight_decay"],
        lr_scheduler_type=tr["lr_scheduler_type"], warmup_ratio=tr["warmup_ratio"], per_device_train_batch_size=tr["per_device_train_batch_size"],
        per_device_eval_batch_size=tr["per_device_eval_batch_size"], gradient_accumulation_steps=tr["gradient_accumulation_steps"],
        max_grad_norm=tr["max_grad_norm"], logging_steps=tr["logging_steps"], eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False, dataloader_num_workers=0,
        bf16=True, tf32=True, optim=cfg["optimizer"], gradient_checkpointing=False, report_to=["none"], remove_unused_columns=False,
        label_names=["hard"], ddp_find_unused_parameters=False, group_by_length=False, log_level="info" if is_main() else "warning")
    train_ds = PairedRankingDataset(feats["a"]["train"], feats["b"]["train"], int(cfg["data_seed"]))
    eval_sets = {"a": PlainRankingDataset(feats["a"]["val"]), "b": PlainRankingDataset(feats["b"]["val"])}
    trainer = RankingTrainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=eval_sets["a"], data_collator=RankingCollator(tok.pad_token_id),
                             eval_sets=eval_sets, callbacks=[PairingCallback(train_ds)])
    world = trainer.args.world_size
    per_update = tr["per_device_train_batch_size"] * tr["gradient_accumulation_steps"] * world
    log(f"world_size={world} pairs/update={per_update} (= {2 * per_update} examples); updates/epoch~{len(train_ds) // per_update}")
    t0 = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    result = trainer.train()
    runtime = time.time() - t0
    final = trainer.evaluate()
    if is_main():
        trainer.model.save_pretrained(os.path.join(out_dir, "adapter_final"))
        tok.save_pretrained(os.path.join(out_dir, "tokenizer"))
        st = trainer.state
        metrics = {"experiment_name": cfg["experiment_name"], "direction": cfg["direction"], "condition": cond, "held_out_task": held_out,
                   "sources": {k: {**frozen[k], "train_length_stats": stats[k]["train"], "val_length_stats": stats[k]["val"]} for k in ("a", "b")},
                   "candidate_token_ids": cand_ids, "prompt_template_sha256": prompt_template_sha256(), "base_model": cfg["model_name_or_path"], "base_model_ref": model_ref,
                   "lora": lo, "optimizer": cfg["optimizer"], "training": tr, "training_seed": seed, "data_seed": int(cfg["data_seed"]), "world_size": world,
                   "examples_per_update": 2 * per_update, "max_seq_length": cfg["max_seq_length"], "trainable_parameters": trainable, "total_parameters": total,
                   "train_result": dict(result.metrics), "final_eval": final, "best_metric": st.best_metric, "best_model_checkpoint": st.best_model_checkpoint,
                   "global_steps": st.global_step, "log_history": st.log_history, "training_runtime_s": runtime,
                   "max_gpu_memory_allocated_gib": (torch.cuda.max_memory_allocated() / 2**30) if torch.cuda.is_available() else None,
                   "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "attn_implementation": attn, "drop_low_contrast": cfg.get("drop_low_contrast", True),
                   "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
        with open(os.path.join(out_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=1)
        os.system(f"sha256sum {out_dir}/adapter_final/adapter_model.safetensors {out_dir}/adapter_final/adapter_config.json > {out_dir}/adapter_final_sha256.txt")
        with open(os.path.join(out_dir, "TRAINING_COMPLETE"), "w") as f:
            f.write(metrics["finished_utc"] + "\n")
        log(f"saved adapter_final + metrics.json to {out_dir} ({runtime / 60:.1f} min); final eval {final}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
