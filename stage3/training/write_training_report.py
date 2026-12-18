"""Assemble <output_dir>/training_report.md for a Stage-3 run from metrics.json, smoke_test.json, environment.txt and config.yaml
(stage3 plan rev 2, section 15).  The report carries the lines the evaluation preflight reads: 'TRAINING COMPLETE.' and
'format smoke-test    = PASS|PARTIAL|FAIL {...}'."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
STAGE3 = os.path.abspath(os.path.join(HERE, ".."))
for p in (HERE, STAGE3):
    if p not in sys.path:
        sys.path.insert(0, p)
from train_stage3 import resolve  # noqa: E402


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
    hist = m["log_history"]
    train = [(h["step"], h["loss"], h.get("loss_a"), h.get("loss_b")) for h in hist if "loss" in h and "loss_a" in h]
    evals = [(h.get("epoch"), h.get("eval_loss"), h.get("eval_a_loss"), h.get("eval_b_loss")) for h in hist if "eval_loss" in h and "eval_a_loss" in h]
    A, B = m["sources"]["a"], m["sources"]["b"]
    L = [f"# Training report — {m['experiment_name']} ({m['run']}: {A['task']} + {B['task']} -> held out {m['held_out_task']})", "",
         f"Generated: {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}", "", "## Data", "", "```text"]
    for k, S in (("a", A), ("b", B)):
        L += [f"source {k} = {S['task']}: train {S['n_train']} rows (subset sha256 {S['subset_sha256'][:16]}…), val {S['n_val']} rows",
              f"  train tokens mean/p95/max = {S['train_length_stats']['mean']:.0f}/{S['train_length_stats']['p95']:.0f}/{S['train_length_stats']['max']}; "
              f"supervised tokens total {S['train_length_stats']['supervised_tokens_total']:,} (mean {S['train_length_stats']['supervised_tokens_mean']:.0f}/dialogue)"]
    L += [f"task weights         = a {m['task_weights']['a']} / b {m['task_weights']['b']} (token mean per task per microbatch)",
          f"held-out task        = {m['held_out_task']} (no row read)", "```", "", "## Student", "", "```text",
          f"base model           = {m['base_model']} (loaded from {m['base_model_ref']})", f"parameter count      = {m['total_parameters']:,}",
          f"LoRA target modules  = {', '.join(m['lora']['target_modules'])}", f"LoRA r/alpha/dropout = {m['lora']['r']} / {m['lora']['alpha']} / {m['lora']['dropout']}",
          f"trainable parameters = {m['trainable_parameters']:,} ({m['trainable_percent']:.3f}%)", f"attention            = {m['attn_implementation']}", "```", "",
          "## Optimization", "", "```text", f"epochs               = {cfg['training']['num_train_epochs']}", f"learning rate        = {cfg['training']['learning_rate']}",
          f"pairs / update       = {m['pairs_per_update']} (= {m['dialogues_per_update']} dialogues; {m['world_size']} GPUs x 1 pair x GA {cfg['training']['gradient_accumulation_steps']})",
          f"max sequence length  = {m['max_seq_length']} (longest example {max(A['train_length_stats']['max'], B['train_length_stats']['max'])}; 0 truncated)",
          f"optimizer            = {m['optimizer']} (weight decay {cfg['training']['weight_decay']}); scheduler {cfg['training']['lr_scheduler_type']}, warmup {cfg['training']['warmup_ratio']}",
          f"seed                 = {m['training_seed']} (data seed {m['data_seed']}; the A/B pairing is re-drawn every epoch)",
          f"loss                 = 0.5 tokmean_A + 0.5 tokmean_B per microbatch (assistant-only, <|eot_id|> supervised); global steps {m['global_steps']}", "```", "",
          "## Hardware", "", "```text", f"Slurm job ID         = {m.get('slurm_job_id')}"] + [f"GPU                  = {g}" for g in gpus] + [
          f"CPU count            = {envd.get('SLURM_CPUS_PER_TASK', '')}", f"wall-clock training  = {m['training_runtime_s'] / 60:.1f} min",
          f"max GPU memory (rank0)= {m['max_gpu_memory_allocated_gib']:.1f} GiB" if m.get("max_gpu_memory_allocated_gib") else "max GPU memory       = n/a", "```", "",
          "## Results", "", "```text"]
    if train:
        L += [f"initial train loss   = {train[0][1]:.4f} (step {train[0][0]}; {A['task']} {train[0][2]:.4f} / {B['task']} {train[0][3]:.4f})",
              f"final train loss     = {train[-1][1]:.4f} (step {train[-1][0]}; {A['task']} {train[-1][2]:.4f} / {B['task']} {train[-1][3]:.4f})"]
    for ep, bal, la, lb in evals:
        L.append(f"eval loss epoch {ep:<6} = balanced {bal:.4f} ({A['task']} {la:.4f} / {B['task']} {lb:.4f})")
    L += [f"best eval loss       = {m['best_metric']}", f"best checkpoint      = {m['best_model_checkpoint']}", f"final adapter path   = {os.path.join(out, 'adapter_final')}"]
    if smoke:
        fs = {t: v["format_smoke"] for t, v in smoke["sources"].items()}
        L += [f"format smoke-test    = {smoke['status']} {json.dumps(fs)} of {json.dumps({t: v['format_smoke_totals'] for t, v in smoke['sources'].items()})} "
              f"(before the first / a middle / the final assistant turn; synthetic val rows only)",
              "forward-pass loss    = " + "; ".join(f"{t} {v['forward_loss_mean']:.4f} ({v['n_rows']} val rows)" for t, v in smoke["sources"].items()),
              "teacher agreement    = " + "; ".join(f"{t} {v['agreement_with_teacher']}" for t, v in smoke["sources"].items())]
    L += ["```", "", "TRAINING COMPLETE.", ""]
    with open(os.path.join(out, "training_report.md"), "w") as f:
        f.write("\n".join(L))
    print("\n".join(L[-12:]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
