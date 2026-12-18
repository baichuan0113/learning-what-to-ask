"""Stage 3b OPTION 1 (joint policy + ranking): LoRA on Llama-3.1-8B-Instruct trained on BOTH the canonical Stage-2 source dialogues (the
Stage-2/Track-C assistant-token loss, which teaches the information-seeking policy) and the Stage 3b ranking examples (8-way loss on the
candidate letter), task-balanced: per microbatch  0.5 * (CE_dlg_A + w * L_rank_A) + 0.5 * (CE_dlg_B + w * L_rank_B).
Epoch = one pass over the 1,800 dialogues of each source (the Stage-3 schedule); ranking examples are drawn afresh each epoch.

    torchrun --standalone --nproc_per_node=2 training/train_joint.py --config configs/train/MW_to_C_joint_soft.yaml

The held-out task is never read.  Refuses to overwrite a completed run."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time

import numpy as np
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
STAGE3B = os.path.abspath(os.path.join(HERE, ".."))
STAGE3 = os.path.abspath(os.path.join(STAGE3B, ".."))
for p in (HERE, os.path.join(STAGE3B, "build"), os.path.join(STAGE3, "training")):
    if p not in sys.path:
        sys.path.insert(0, p)
from dataset import PadCollator, length_stats as dlg_length_stats, load_sft_rows, tokenize_rows  # noqa: E402  (stage3/training)
from loss import candidate_logits, ranking_loss  # noqa: E402
from ranking_data import (PAD_TOKEN, RankingCollator, candidate_token_ids, length_stats, load_examples, sha256_file,  # noqa: E402
                          tokenize_examples)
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


class JointDataset(torch.utils.data.Dataset):
    """Item i of epoch e = (dialogue_a, rank_a, dialogue_b, rank_b); dialogues: independent seeded permutations (every dialogue of both
    sources once per epoch, the larger source sets the length); ranking examples: a fresh seeded draw without replacement per epoch."""

    def __init__(self, dlg_a, dlg_b, rank_a, rank_b, seed: int):
        self.dlg = (list(dlg_a), list(dlg_b))
        self.rank = (list(rank_a), list(rank_b))
        self.seed = int(seed)
        self.n = max(len(dlg_a), len(dlg_b))
        self.set_epoch(0)

    @staticmethod
    def _cycle_perm(rng, n_items, n):
        return np.concatenate([rng.permutation(n_items) for _ in range((n + n_items - 1) // n_items)])[: n]

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)
        self.perms = []
        for k in range(2):
            rd = np.random.RandomState(self.seed * 7919 + 4 * self.epoch + k)
            rr = np.random.RandomState(self.seed * 104729 + 4 * self.epoch + 2 + k)
            self.perms.append((self._cycle_perm(rd, len(self.dlg[k]), self.n), self._cycle_perm(rr, len(self.rank[k]), self.n)))

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        out = {}
        for k, name in enumerate("ab"):
            pd, pr = self.perms[k]
            d, r = self.dlg[k][int(pd[i])], self.rank[k][int(pr[i])]
            out[f"dlg_{name}"] = {"input_ids": d["input_ids"], "labels": d["labels"], "attention_mask": d["attention_mask"]}
            out[f"rank_{name}"] = {"input_ids": r["input_ids"], "teacher": r["teacher"], "hard": r["hard"]}
        return out


class JointCollator:
    def __init__(self, pad_id: int):
        self.dlg = PadCollator(pad_id)
        self.rank = RankingCollator(pad_id)

    def __call__(self, batch):
        if batch and "dlg_a" in batch[0]:
            return {k: (self.dlg._pad([x[k] for x in batch]) if k.startswith("dlg") else self.rank._pad([x[k] for x in batch])) for k in batch[0]}
        if batch and "teacher" in batch[0]:
            return self.rank._pad(batch)
        return self.dlg._pad(batch)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--max-train-rows", type=int, default=None, dest="max_rows", help="smoke: first N dialogues / ranking examples per source")
    ap.add_argument("--output-dir", default=None, dest="output_dir")
    ap.add_argument("--epochs", type=float, default=None)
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
    w_rank = float(cfg.get("ranking_weight", 1.0))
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
    log(f"candidate token ids: {dict(zip('ABCDEFGH', cand_ids))}; ranking weight {w_rank}")

    dlg, rank, stats, frozen = {}, {}, {}, {}
    n_val_dlg = int(cfg.get("dialogue_val_rows", 100))
    for k in ("a", "b"):
        s = cfg["sources"][k]
        task = s["task"]
        assert task in TASKS and task != held_out, (task, held_out)
        for path in (s["dialogues_train"], s["dialogues_val"], s["train"], s["val"]):
            assert held_out not in os.path.basename(resolve(path)) and "official" not in os.path.basename(resolve(path)), path
        canonical = bool(cfg.get("canonical_dialogues", True))
        d_train = load_sft_rows(resolve(s["dialogues_train"]), task, canonical)
        d_val = load_sft_rows(resolve(s["dialogues_val"]), task, canonical)[: n_val_dlg]
        r_train = load_examples(resolve(s["train"]), cfg.get("drop_low_contrast", True))
        r_val = load_examples(resolve(s["val"]), cfg.get("drop_low_contrast", True))
        if args.max_rows:
            d_train, d_val, r_train, r_val = d_train[: args.max_rows], d_val[: max(4, args.max_rows // 4)], r_train[: args.max_rows], r_val[: max(8, args.max_rows // 4)]
        if cond == "teacher":
            assert all(r.get("teacher_action_id") is not None for r in r_train + r_val), f"{task}: teacher condition needs the *_teacher.jsonl variant"
        dlg[k] = {"train": tokenize_rows(tok, d_train, task, f"tokenize {task} dialogues", cfg["supervise_eot"], is_main()),
                  "val": tokenize_rows(tok, d_val, task, f"tokenize {task} val dialogues", cfg["supervise_eot"], is_main())}
        rank[k] = {"train": tokenize_examples(tok, r_train, cond, seed, task), "val": tokenize_examples(tok, r_val, cond, seed, task)}
        stats[k] = {"dlg_train": dlg_length_stats(dlg[k]["train"]), "dlg_val": dlg_length_stats(dlg[k]["val"]),
                    "rank_train": length_stats(rank[k]["train"]), "rank_val": length_stats(rank[k]["val"])}
        for name, st in stats[k].items():
            if st["max"] > int(cfg["max_seq_length"]):
                raise RuntimeError(f"{task} {name}: longest sequence {st['max']} > max_seq_length {cfg['max_seq_length']}")
        frozen[k] = {"task": task, "dialogues_train": resolve(s["dialogues_train"]), "dialogues_train_sha256": sha256_file(resolve(s["dialogues_train"])),
                     "dialogues_val": resolve(s["dialogues_val"]), "rank_train": resolve(s["train"]), "rank_train_sha256": sha256_file(resolve(s["train"])),
                     "rank_val": resolve(s["val"]), "n_dialogues": len(dlg[k]["train"]), "n_rank": len(rank[k]["train"]), "condition": cond, "canonical_dialogues": canonical}
        log(f"{task}: dialogues train {stats[k]['dlg_train']['n']} (max {stats[k]['dlg_train']['max']} tok, supervised mean {stats[k]['dlg_train']['supervised_tokens_mean']:.0f}); "
            f"ranking train {stats[k]['rank_train']['n']} (max {stats[k]['rank_train']['max']} tok); val dialogues {stats[k]['dlg_val']['n']}, val ranking {stats[k]['rank_val']['n']}")

    attn = cfg.get("attn_implementation", "sdpa")
    model = AutoModelForCausalLM.from_pretrained(model_ref, dtype=torch.bfloat16, attn_implementation=attn, local_files_only=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lo = cfg["lora"]
    model = get_peft_model(model, LoraConfig(r=lo["r"], lora_alpha=lo["alpha"], lora_dropout=lo["dropout"], bias=lo["bias"],
                                             target_modules=list(lo["target_modules"]), task_type="CAUSAL_LM"))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log(f"trainable {trainable:,} / {total:,} ({100 * trainable / total:.3f}%)")

    class JointTrainer(Trainer):
        def __init__(self, *a, eval_sets=None, **kw):
            super().__init__(*a, **kw)
            self.eval_sets = eval_sets or {}
            self.model_accepts_loss_kwargs = False

        def _dlg_loss(self, model, part):
            return model(input_ids=part["input_ids"], attention_mask=part["attention_mask"], labels=part["labels"]).loss

        def _rank_loss(self, model, part):
            out = model(input_ids=part["input_ids"], attention_mask=part["attention_mask"])
            z = candidate_logits(out.logits, part["last_index"], cand_ids)
            return ranking_loss(z, part, cond), z

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            parts = {}
            for name in "ab":
                parts[f"dlg_{name}"] = self._dlg_loss(model, inputs[f"dlg_{name}"])
                parts[f"rank_{name}"], _ = self._rank_loss(model, inputs[f"rank_{name}"])
            loss = 0.5 * (parts["dlg_a"] + w_rank * parts["rank_a"]) + 0.5 * (parts["dlg_b"] + w_rank * parts["rank_b"])
            if torch.is_grad_enabled():
                self._last_parts = {k: float(v.detach()) for k, v in parts.items()}
            return (loss, None) if return_outputs else loss

        def log(self, logs, *a, **kw):
            parts = getattr(self, "_last_parts", None)
            if parts and "loss" in logs:
                logs.update(parts)
            super().log(logs, *a, **kw)

        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
            model = self.model
            model.eval()
            res = {}
            with torch.no_grad():
                for name in "ab":
                    tot, n = 0.0, 0
                    for batch in self.get_eval_dataloader(self.eval_sets[f"dlg_{name}"]):
                        batch = self._prepare_inputs(batch)
                        tot += float(self._dlg_loss(model, batch)) * batch["input_ids"].shape[0]
                        n += batch["input_ids"].shape[0]
                    rt, rn, top1, choices = 0.0, 0, 0, np.zeros(K)
                    for batch in self.get_eval_dataloader(self.eval_sets[f"rank_{name}"]):
                        batch = self._prepare_inputs(batch)
                        loss, z = self._rank_loss(model, batch)
                        rt += float(loss) * batch["input_ids"].shape[0]
                        rn += batch["input_ids"].shape[0]
                        ch = z.argmax(-1)
                        top1 += int((ch == batch["hard"]).sum())
                        for c in ch.tolist():
                            choices[c] += 1
                    if torch.distributed.is_available() and torch.distributed.is_initialized():
                        t = torch.tensor([tot, n, rt, rn, top1], device=self.args.device, dtype=torch.float64)
                        torch.distributed.all_reduce(t)
                        tot, n, rt, rn, top1 = float(t[0]), int(t[1]), float(t[2]), int(t[3]), int(t[4])
                    res[f"{metric_key_prefix}_{name}_dlg_loss"] = tot / max(1, n)
                    res[f"{metric_key_prefix}_{name}_rank_loss"] = rt / max(1, rn)
                    res[f"{metric_key_prefix}_{name}_rank_hard_top1"] = top1 / max(1, rn)
                    res[f"{metric_key_prefix}_{name}_rank_choice_max_share"] = float(choices.max() / max(1, choices.sum()))
            res[f"{metric_key_prefix}_loss"] = 0.5 * (res[f"{metric_key_prefix}_a_dlg_loss"] + w_rank * res[f"{metric_key_prefix}_a_rank_loss"]) + \
                0.5 * (res[f"{metric_key_prefix}_b_dlg_loss"] + w_rank * res[f"{metric_key_prefix}_b_rank_loss"])
            res["epoch"] = self.state.epoch
            self.log(res)
            self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, res)
            model.train()
            return res

    class EpochCallback(TrainerCallback):
        def __init__(self, ds):
            self.ds = ds

        def on_epoch_begin(self, args, state, control, **kw):
            self.ds.set_epoch(int(state.epoch or 0))

    class Plain(torch.utils.data.Dataset):
        def __init__(self, feats, kind):
            self.f, self.kind = list(feats), kind

        def __len__(self):
            return len(self.f)

        def __getitem__(self, i):
            f = self.f[i]
            return ({"input_ids": f["input_ids"], "labels": f["labels"], "attention_mask": f["attention_mask"]} if self.kind == "dlg"
                    else {"input_ids": f["input_ids"], "teacher": f["teacher"], "hard": f["hard"]})

    targs = TrainingArguments(
        output_dir=os.path.join(out_dir, "checkpoints"), seed=seed, data_seed=int(cfg["data_seed"]),
        num_train_epochs=tr["num_train_epochs"], learning_rate=tr["learning_rate"], weight_decay=tr["weight_decay"],
        lr_scheduler_type=tr["lr_scheduler_type"], warmup_ratio=tr["warmup_ratio"], per_device_train_batch_size=tr["per_device_train_batch_size"],
        per_device_eval_batch_size=tr["per_device_eval_batch_size"], gradient_accumulation_steps=tr["gradient_accumulation_steps"],
        max_grad_norm=tr["max_grad_norm"], logging_steps=tr["logging_steps"], eval_strategy="epoch", save_strategy="epoch", save_total_limit=3,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False, dataloader_num_workers=0,
        bf16=True, tf32=True, optim=cfg["optimizer"], gradient_checkpointing=False, report_to=["none"], remove_unused_columns=False,
        label_names=["labels"], ddp_find_unused_parameters=False, group_by_length=False, log_level="info" if is_main() else "warning")
    train_ds = JointDataset(dlg["a"]["train"], dlg["b"]["train"], rank["a"]["train"], rank["b"]["train"], int(cfg["data_seed"]))
    eval_sets = {"dlg_a": Plain(dlg["a"]["val"], "dlg"), "dlg_b": Plain(dlg["b"]["val"], "dlg"), "rank_a": Plain(rank["a"]["val"], "rank"), "rank_b": Plain(rank["b"]["val"], "rank")}
    trainer = JointTrainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=eval_sets["dlg_a"], data_collator=JointCollator(tok.pad_token_id),
                           eval_sets=eval_sets, callbacks=[EpochCallback(train_ds)])
    world = trainer.args.world_size
    per_update = tr["per_device_train_batch_size"] * tr["gradient_accumulation_steps"] * world
    log(f"world_size={world} items/update={per_update} (= {2 * per_update} dialogues + {2 * per_update} ranking examples); updates/epoch~{len(train_ds) // per_update}")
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
        metrics = {"experiment_name": cfg["experiment_name"], "direction": cfg["direction"], "condition": cond, "joint": True, "ranking_weight": w_rank,
                   "held_out_task": held_out, "sources": {k: {**frozen[k], "stats": stats[k]} for k in ("a", "b")},
                   "candidate_token_ids": cand_ids, "prompt_template_sha256": prompt_template_sha256(), "base_model": cfg["model_name_or_path"], "base_model_ref": model_ref,
                   "lora": lo, "optimizer": cfg["optimizer"], "training": tr, "training_seed": seed, "data_seed": int(cfg["data_seed"]), "world_size": world,
                   "items_per_update": per_update, "max_seq_length": cfg["max_seq_length"], "trainable_parameters": trainable, "total_parameters": total,
                   "train_result": dict(result.metrics), "final_eval": final, "best_metric": st.best_metric, "best_model_checkpoint": st.best_model_checkpoint,
                   "global_steps": st.global_step, "log_history": st.log_history, "training_runtime_s": runtime,
                   "max_gpu_memory_allocated_gib": (torch.cuda.max_memory_allocated() / 2**30) if torch.cuda.is_available() else None,
                   "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "attn_implementation": attn,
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
