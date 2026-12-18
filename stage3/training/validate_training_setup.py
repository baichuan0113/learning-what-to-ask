"""Stage-3 training preflight (CPU, login node; also run inside the job) for one leave-one-task-out config
(stage3 plan rev 2, section 14 "Training QC").

    python stage3/training/validate_training_setup.py --config stage3/training/configs/movie_word_to_circuit.yaml \
        [--slurm-script stage3/scripts/stage3_train_S3A.sbatch] [--skip-pytest]

Checks: the two sources verify against their subset manifests and the Stage-2 frozen lists (train_stage3.verify_source);
the held-out task appears nowhere; the recipe equals the Stage-2 anchor recipe except the documented pair-batch differences;
16 dialogues per update; every dialogue of both sources tokenizes below max_seq_length (0 truncation) with the exact
assistant mask; supervised-token shares per source before weighting; base checkpoint cached; LoRA targets; output dir
unique; pytest (stage3/training/tests); Slurm script shape.  Verdict READY FOR SBATCH / NOT READY; report in stage3/docs/."""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
STAGE3 = os.path.abspath(os.path.join(HERE, ".."))
for p in (HERE, STAGE3):
    if p not in sys.path:
        sys.path.insert(0, p)
from assistant_masking import build_input_and_labels, check_mask  # noqa: E402
from dataset import assert_no_truncation, length_stats, load_sft_rows, tokenize_rows  # noqa: E402
from train_stage3 import TASKS, resolve, verify_source  # noqa: E402

ANCHOR = "/path/to/REPO_ROOT/stage2/word/hpc_bundle_word/training/configs/elbo_eig_v2_llama31_8b_lora_seed0.yaml"
RECIPE_KEYS = ("lora", "optimizer", "chat_template", "pad_token", "supervise_eot", "assistant_only_loss", "method", "dtype", "attn_implementation",
               "gradient_checkpointing", "expected_num_gpus", "training_seed", "data_seed", "packing")
TRAINING_KEYS = ("num_train_epochs", "learning_rate", "weight_decay", "lr_scheduler_type", "warmup_ratio", "gradient_accumulation_steps",
                 "max_grad_norm", "logging_steps", "eval_strategy", "save_strategy", "save_total_limit", "load_best_model_at_end",
                 "metric_for_best_model", "greater_is_better", "bf16", "tf32", "fp16")
EXPECTED_DIFF = {"per_device_train_batch_size": (1, 2), "dataloader_num_workers": (0, 4), "per_device_eval_batch_size": (2, 2)}
LLAMA_MODULES = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


def hf_snapshot(repo):
    root = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub", "models--" + repo.replace("/", "--"), "snapshots")
    for s in sorted(glob.glob(os.path.join(root, "*"))):
        if os.path.exists(os.path.join(s, "config.json")) and glob.glob(os.path.join(s, "*.safetensors")):
            return s
    return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--slurm-script", default=None, dest="slurm_script")
    ap.add_argument("--report", default=None)
    ap.add_argument("--skip-pytest", action="store_true", dest="skip_pytest")
    ap.add_argument("--skip-token-scan", action="store_true", dest="skip_scan")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    report = args.report or os.path.join(STAGE3, "docs", f"{cfg['experiment_name']}_train_preflight.md")
    R, hard, warn = {}, [], []

    def check(name, ok, detail="", soft=False):
        R[name] = {"status": "PASS" if ok else ("WARN" if soft else "FAIL"), "detail": str(detail).replace("|", "/")}
        if not ok:
            (warn if soft else hard).append(name)

    ho = cfg["held_out_task"]
    canonical = bool(cfg.get("canonical", False))
    check("Run / held-out task declared", cfg["run"] in ("S3A", "S3B", "S3C") and ho in TASKS, f"{cfg['run']} -> held out {ho}" + (" (Track C canonical data)" if canonical else ""))
    srcs = {}
    for k in ("a", "b"):
        try:
            srcs[k] = verify_source(k, cfg["sources"][k], ho, canonical)
            check(f"Source {k} ({srcs[k]['task']}): subset == manifest, Stage-2 source == frozen list, val file recorded" + (", canonical chain + round trip" if canonical else ""), True,
                  f"{os.path.basename(srcs[k]['subset_file'])} {srcs[k]['subset_sha256'][:12]}…; {srcs[k]['n_subset']} rows; {srcs[k]['selection_rule']}")
        except Exception as e:  # noqa: BLE001
            check(f"Source {k}: verification", False, repr(e))
    if len(srcs) == 2:
        check("Sources are the two non-held-out tasks", {srcs['a']['task'], srcs['b']['task'], ho} == set(TASKS) and srcs['a']['task'] != srcs['b']['task'])
        check("Held-out task appears in no data path", all(ho not in os.path.basename(p) for s in srcs.values() for p in (s["subset_file"], s["val_file"])))
    # recipe
    anchor = yaml.safe_load(open(ANCHOR))
    diff = [k for k in RECIPE_KEYS if anchor.get(k) != cfg.get(k)] + [f"training.{k}" for k in TRAINING_KEYS if anchor["training"].get(k) != cfg["training"].get(k)]
    check("Recipe equals the Stage-2 anchor (LoRA r32/a64/0.05, 3 epochs, lr 2e-4 cosine, warmup 0.03, AdamW fused wd 0.01, bf16, GA 4, seed 0)", not diff, diff or "identical")
    dd = {k: (cfg["training"].get(k), anchor["training"].get(k)) for k in EXPECTED_DIFF}
    check("Documented pair-batch differences only (batch 1 pair vs 2, workers 0 vs 4, eval batch 2)", dd == EXPECTED_DIFF, dd)
    tr = cfg["training"]
    per_update = 2 * tr["per_device_train_batch_size"] * tr["gradient_accumulation_steps"] * int(cfg["expected_num_gpus"])
    check("16 dialogues per update, 225 updates per epoch, 675 in total", per_update == 16 and 1800 * 2 // per_update == 225, f"{per_update} dialogues/update")
    check("max_seq_length 6144, task weights 0.5/0.5, pair unit", int(cfg["max_seq_length"]) == 6144 and cfg["balanced_loss"]["task_weights"] == {"a": 0.5, "b": 0.5}
          and cfg["balanced_loss"]["unit"] == "pair")
    check("LoRA target modules are the Llama projections", set(cfg["lora"]["target_modules"]) == LLAMA_MODULES)
    snap = hf_snapshot(cfg["model_name_or_path"])
    check("Base checkpoint available locally", snap is not None, snap or "not in the HF cache")
    # token scan
    if args.skip_scan:
        R["Token-length scan (0 truncation at 6144) + assistant mask"] = {"status": "SKIP", "detail": "--skip-token-scan"}
    elif len(srcs) == 2:
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(os.environ.get("MTP_BASE_MODEL", "").strip() or cfg["model_name_or_path"], local_files_only=True)
            tok.pad_token = cfg["pad_token"]
            shares = {}
            for k in ("a", "b"):
                task = srcs[k]["task"]
                rows = load_sft_rows(srcs[k]["subset_file"], task, canonical)
                vrows = load_sft_rows(srcs[k]["val_file"], task, canonical)
                ft = tokenize_rows(tok, rows, task, f"scan {task} train", cfg["supervise_eot"], show_progress=False)
                fv = tokenize_rows(tok, vrows, task, f"scan {task} val", cfg["supervise_eot"], show_progress=False)
                st, sv = length_stats(ft), length_stats(fv)
                assert_no_truncation(st, cfg["max_seq_length"], f"{task} train")
                assert_no_truncation(sv, cfg["max_seq_length"], f"{task} val")
                for r in rows[:3] + vrows[:2]:
                    chk = check_mask(tok, r["messages"], build_input_and_labels(tok, r["messages"], cfg["supervise_eot"]))
                    assert all(chk.values()), (task, chk)
                shares[task] = st["supervised_tokens_total"]
                check(f"Token-length scan {task}: train {st['n']} rows, tokens mean/p95/max {st['mean']:.0f}/{st['p95']:.0f}/{st['max']}, supervised mean {st['supervised_tokens_mean']:.0f}; "
                      f"val {sv['n']} rows max {sv['max']}; 0 truncation at {cfg['max_seq_length']}; mask exact", True, "")
            tot = sum(shares.values())
            check("Supervised-token share before weighting (the imbalance the 0.5/0.5 objective neutralises)", True,
                  {t: f"{v} ({100 * v / tot:.1f} %)" for t, v in shares.items()})
        except Exception as e:  # noqa: BLE001
            check("Token-length scan (0 truncation at 6144) + assistant mask", False, repr(e))
    out = resolve(cfg["output_dir"])
    if os.path.exists(os.path.join(out, "adapter_final")) or os.path.exists(os.path.join(out, "metrics.json")):
        check("Output directory unique", False, f"{out} already holds a completed run")
    elif os.path.isdir(out) and os.listdir(out):
        check("Output directory unique", False, f"{out} exists and is not empty (resume only on explicit human request)")
    else:
        check("Output directory unique", True, out)
    if args.skip_pytest:
        R["Pytest (stage3/training/tests)"] = {"status": "SKIP", "detail": "--skip-pytest"}
    else:
        t = subprocess.run([sys.executable, "-m", "pytest", os.path.join(HERE, "tests"), "-q", "-p", "no:cacheprovider"], capture_output=True, text=True)
        check("Pytest (stage3/training/tests)", t.returncode == 0, ([l for l in t.stdout.splitlines() if l.strip()] or [""])[-1])
    if args.slurm_script:
        sp = os.path.abspath(args.slurm_script)
        s = open(sp).read() if os.path.exists(sp) else ""
        body = "\n".join(l for l in s.splitlines() if not l.strip().startswith("#"))
        drv = open(os.path.join(STAGE3, "scripts", "stage3_train_driver.sh")).read()
        check("Slurm script (batch, account, gpu:2, driver with torchrun nproc 2 + post-train checks + report, no sbatch inside)",
              bool(s) and "--partition=batch" in s and "--account=YOUR_SLURM_ACCOUNT" in s and "--gres=gpu:2" in s and "sbatch " not in body
              and "stage3_train_driver.sh" in body and os.path.basename(args.config) in body and "--nproc_per_node=2" in drv
              and "post_train_checks.py" in drv and "write_training_report.py" in drv, sp)
    R["sbatch NOT executed by this preflight"] = {"status": "PASS", "detail": "the human submits"}
    ready = not hard
    L = [f"# Stage-3 training preflight: {cfg['experiment_name']} ({cfg['run']}: {srcs.get('a', {}).get('task')} + {srcs.get('b', {}).get('task')} -> held out {ho})", "",
         f"Generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')} on {os.uname().nodename} with {sys.executable}", "",
         "| Check | Status | Detail |", "|---|---|---|"] + [f"| {k} | {v['status']} | {v['detail']} |" for k, v in R.items()]
    L += ["", "```text", ("READY FOR SBATCH" + (f" (WARN: {', '.join(warn)})" if warn else "")) if ready else "NOT READY: " + ", ".join(hard), "```", ""]
    os.makedirs(os.path.dirname(os.path.abspath(report)), exist_ok=True)
    with open(report, "w") as f:
        f.write("\n".join(L))
    with open(os.path.splitext(report)[0] + ".json", "w") as f:
        json.dump(R, f, indent=1)
    print("\n".join(L))
    return 0 if ready else 1


if __name__ == "__main__":
    sys.exit(main())
