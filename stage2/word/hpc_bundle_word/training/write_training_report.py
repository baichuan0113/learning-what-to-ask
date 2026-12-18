"""Assemble <output_dir>/training_report.md (circuit plan section 25; movie plan section 17; word plan D7) from
metrics.json, smoke_test.json, environment.txt and config.yaml.  Ported from the movie writer; teacher display names come
from stage2_word_guess.common.TEACHER_DISPLAY and the smoke line reports the three word prefixes (before attempt 1 /
attempt 2 / the final attempt) plus the candidates check and the guess agreement with the teacher."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)
from stage2_word_guess.common import TEACHER_DISPLAY  # noqa: E402


def resolve(p):
    return p if os.path.isabs(p) else os.path.join(BUNDLE, p)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    out = resolve(cfg["output_dir"])
    m = json.load(open(os.path.join(out, "metrics.json")))
    smoke = json.load(open(os.path.join(out, "smoke_test.json"))) if os.path.exists(os.path.join(out, "smoke_test.json")) else {}
    env = open(os.path.join(out, "environment.txt")).read().splitlines()
    envd = {l.split(":", 1)[0]: l.split(":", 1)[1].strip() for l in env if ":" in l and not l.startswith(" ")}
    gpus = [l for l in env if l.startswith("gpu[")]
    train_losses = [(h["step"], h["loss"]) for h in m["log_history"] if "loss" in h]
    evals = [(h.get("epoch"), h["eval_loss"]) for h in m["log_history"] if "eval_loss" in h]
    lo, tr = m["lora"], cfg["training"]
    fs = smoke.get("format_smoke", {})
    L = [f"# Training report — {m['experiment_name']}\n",
         f"Generated: {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}\n",
         "## Data\n", "```text",
         f"teacher              = {m['teacher']} ({TEACHER_DISPLAY.get(m['teacher'], m['teacher'])}); dataset = {cfg.get('dataset', m['teacher'])}, variant = {cfg.get('variant', 'scratchpad')}",
         f"train rows           = {m['train_rows']}", f"val rows             = {m['val_rows']}",
         f"train file           = {cfg['train_file']}", f"train file hash      = {m['frozen']['train_file_sha256']}",
         f"val file             = {cfg['val_file']}", f"val file hash        = {m['frozen']['val_file_sha256']}",
         f"frozen manifest hash = {m['frozen']['frozen_manifest_sha256']}",
         f"prompt hash          = {m['frozen']['prompt_template_sha256']}",
         f"inventory rebalancing= {cfg['inventory_rebalancing']}   packing = {cfg['packing']}",
         "```\n", "## Student\n", "```text",
         f"base model           = {m['base_model']} (loaded from {m.get('base_model_ref', m['base_model'])})", f"parameter count      = {m['total_parameters']:,}",
         f"LoRA target modules  = {', '.join(lo['target_modules'])}",
         f"LoRA r/alpha/dropout = {lo['r']} / {lo['alpha']} / {lo['dropout']}",
         f"trainable parameters = {m['trainable_parameters']:,} ({m['trainable_percent']:.3f}%)",
         f"attention            = {m['attn_implementation']}",
         *([f"chat template        = {m.get('chat_template', 'model_default')} ({m['tokenizer']['family']}; pad {m['tokenizer']['pad_token']}, eos {m['tokenizer']['eos_token']})"]
           if m.get("tokenizer") else []),                                                    # 2026-11-10: written by the second-backbone trainer only
         "```\n", "## Optimization\n", "```text",
         f"epochs               = {tr['num_train_epochs']}", f"learning rate        = {tr['learning_rate']}",
         f"global batch size    = {m['global_batch_size']} dialogues/update ({m['world_size']} GPUs x {tr['per_device_train_batch_size']} x {tr['gradient_accumulation_steps']})",
         f"max sequence length  = {m['max_seq_length']} (longest example {max(m['train_length_stats']['max'], m['val_length_stats']['max'])}; 0 truncated)",
         f"optimizer            = {m['optimizer']} (AdamW, weight decay {tr['weight_decay']})",
         f"scheduler            = {tr['lr_scheduler_type']}, warmup ratio {tr['warmup_ratio']}",
         f"seed                 = {m['training_seed']} (data seed {m['data_seed']})",
         f"loss                 = assistant-only (scratchpad + attempts + {m.get('tokenizer', {}).get('eos_token', '<|eot_id|>')}), {m['train_length_stats']['supervised_tokens_total']:,} supervised train tokens",
         "```\n", "## Hardware\n", "```text",
         f"Slurm job ID         = {m.get('slurm_job_id')}", *[f"GPU                  = {g}" for g in gpus],
         f"GPU count            = {envd.get('cuda_available', '')} / {m['world_size']} processes",
         f"CPU count            = {envd.get('SLURM_CPUS_PER_TASK', '')}",
         f"wall-clock training  = {m['training_runtime_s'] / 60:.1f} min",
         f"max GPU memory (rank0)= {m['max_gpu_memory_allocated_gib']:.1f} GiB" if m.get("max_gpu_memory_allocated_gib") else "max GPU memory = n/a",
         "```\n", "## Results\n", "```text",
         f"initial train loss   = {train_losses[0][1]:.4f} (step {train_losses[0][0]})" if train_losses else "train loss = n/a",
         f"final train loss     = {train_losses[-1][1]:.4f} (step {train_losses[-1][0]})" if train_losses else "",
         *[f"eval loss epoch {e:.0f}    = {v:.4f}" for e, v in evals],
         f"best eval loss       = {m['best_metric']}", f"best checkpoint      = {m['best_model_checkpoint']}",
         f"final adapter path   = {os.path.join(out, 'adapter_final')}",
         f"format smoke-test    = {smoke.get('format_smoke_status', 'not run')} {fs.get('well_formed', '')} of {fs.get('rows', '')} "
         f"(before attempt 1 / before attempt 2 / before the final attempt; synthetic val rows only)",
         f"candidates check     = {fs.get('candidates_well_formed', 'n/a')} well-formed, {fs.get('candidates_equal_exact', 'n/a')} equal to the exact consistent set (of {fs.get('rows', '')} x 3 prefixes; n/a for action-only)",
         f"check verdicts (v2)  = {fs.get('check_verdict_accuracy_mean', 'n/a')} mean verdict accuracy vs the exact rule over {fs.get('check_prefixes_judged', 'n/a')} turn>=2 prefixes; "
         f"feedback line correct {fs.get('feedback_line_correct', 'n/a')} (n/a for v1)",
         f"guess agreement      = {fs.get('guess_agreement_with_teacher', 'n/a')} of {fs.get('rows', '')} x 3 prefixes equal the teacher's guess",
         f"forward-pass loss    = {smoke.get('forward_pass_loss_val_mean', 'n/a')} (mean over {fs.get('rows', '')} val rows; row0 {smoke.get('forward_pass_loss_val_row0', 'n/a')})",
         "```\n", "TRAINING COMPLETE.", "Official MTP evaluation has NOT been run."]
    with open(os.path.join(out, "training_report.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"wrote {os.path.join(out, 'training_report.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
