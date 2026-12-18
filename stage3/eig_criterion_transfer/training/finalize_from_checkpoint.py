"""Recover a joint training run whose post-training save failed (e.g. 'Disk quota exceeded' after the checkpoints were written): rebuild
adapter_final from the best checkpoint, save the tokenizer, write metrics.json (the run-invariant fields are copied from a sibling run of the
same direction), adapter_final_sha256.txt and TRAINING_COMPLETE.  CPU only (file copies + tokenizer save).

    python training/finalize_from_checkpoint.py --run outputs/train/MC_to_W_joint_shuffled --sibling outputs/train/MC_to_W_joint_soft \
        --slurm-log logs/s3b_joint_MC_to_W_shuffled_532252.out --slurm-job 532252"""

from __future__ import annotations

import argparse
import ast
import datetime
import hashlib
import json
import os
import re
import shutil
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
STAGE3B = os.path.abspath(os.path.join(HERE, ".."))


def resolve(p):
    return p if os.path.isabs(p) else os.path.join(STAGE3B, p)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--sibling", required=True, help="completed run of the same direction; run-invariant metrics fields are copied from it")
    ap.add_argument("--slurm-log", required=True, help="the failed job's .out log (final eval + train_result dicts are parsed from it)")
    ap.add_argument("--slurm-job", required=True)
    args = ap.parse_args(argv)
    run, sib = resolve(args.run), resolve(args.sibling)
    cfg = yaml.safe_load(open(os.path.join(run, "config.yaml")))
    # best checkpoint from the last trainer_state.json
    cks = sorted([d for d in os.listdir(os.path.join(run, "checkpoints")) if d.startswith("checkpoint-")], key=lambda d: int(d.split("-")[1]))
    st = json.load(open(os.path.join(run, "checkpoints", cks[-1], "trainer_state.json")))
    best = st["best_model_checkpoint"]
    best_dir = os.path.join(run, "checkpoints", os.path.basename(best))
    src_w, ref_w = os.path.join(best_dir, "adapter_model.safetensors"), os.path.join(sib, "adapter_final", "adapter_model.safetensors")
    assert os.path.getsize(src_w) == os.path.getsize(ref_w), (os.path.getsize(src_w), os.path.getsize(ref_w))
    af = os.path.join(run, "adapter_final")
    os.makedirs(af, exist_ok=True)
    for f in ("adapter_model.safetensors", "adapter_config.json", "README.md"):
        shutil.copy2(os.path.join(best_dir, f), os.path.join(af, f))
    assert os.path.getsize(os.path.join(af, "adapter_model.safetensors")) == os.path.getsize(ref_w)
    # tokenizer
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.join(sib, "tokenizer"))  # identical tokenizer (same base model + pad token) saved by the sibling run
    tok.save_pretrained(os.path.join(run, "tokenizer"))
    # metrics.json
    log = open(resolve(args.slurm_log)).read()
    final = ast.literal_eval(re.findall(r"^\{'eval_a_dlg_loss'.*\}$", log, re.M)[-1])
    train_result = ast.literal_eval(re.findall(r"^\{'train_runtime'.*\}$", log, re.M)[-1])
    sm = json.load(open(os.path.join(sib, "metrics.json")))
    metrics = {k: sm[k] for k in ("experiment_name", "direction", "condition", "joint", "ranking_weight", "held_out_task", "sources", "candidate_token_ids",
                                  "prompt_template_sha256", "base_model", "base_model_ref", "lora", "optimizer", "training", "training_seed", "data_seed",
                                  "world_size", "items_per_update", "max_seq_length", "trainable_parameters", "total_parameters", "attn_implementation")}
    metrics.update({"experiment_name": cfg["experiment_name"], "condition": cfg["condition"], "train_result": train_result, "final_eval": final,
                    "best_metric": st["best_metric"], "best_model_checkpoint": best, "global_steps": st["global_step"], "log_history": st["log_history"],
                    "training_runtime_s": train_result["train_runtime"], "max_gpu_memory_allocated_gib": None, "slurm_job_id": args.slurm_job,
                    "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                    "finalized_from_checkpoint": {"checkpoint": os.path.basename(best), "reason": "post-training save failed (OSError 122 Disk quota exceeded); "
                                                  "adapter_final rebuilt from the best checkpoint by training/finalize_from_checkpoint.py; run-invariant fields copied from " + os.path.relpath(sib, STAGE3B)}})
    for k in ("sources",):
        for s in metrics[k].values():
            s["condition"] = cfg["condition"]
    with open(os.path.join(run, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)
    with open(os.path.join(run, "adapter_final_sha256.txt"), "w") as f:
        for name in ("adapter_model.safetensors", "adapter_config.json"):
            f.write(f"{sha256(os.path.join(af, name))}  {os.path.join(af, name)}\n")
    with open(os.path.join(run, "TRAINING_COMPLETE"), "w") as f:
        f.write(metrics["finished_utc"] + " (finalized from " + os.path.basename(best) + ")\n")
    print(f"finalized {run} from {best}: final eval {final}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
